//! One-line "fuel gauge" appended to the end of every tool result.
//!
//! The gauge tells the model how far into its budget it is: how many LLM
//! calls the session has made, how full the context window is, how well the
//! prompt cache is working, what the session has cost and how long it has
//! been working:
//!
//! ```text
//! [gauge turn=6 ctx=42.1k/200k(21%) cache=78% cost=$0.04 elapsed=48s]
//! ```
//!
//! Cache rule: the gauge changes on every call, so it must never be part of
//! the system prompt (or `SOUL.md`). It is only ever appended to `tool`
//! messages, which come after the fixed prefix and are never edited again, so
//! the cached prefix stays byte-for-byte identical.

use std::fmt;
use std::time::Duration;

use crate::config::{Config, PricingConfig};
use crate::delegate::DelegateUsage;
use crate::{SessionTelemetry, TurnTelemetry};

/// A single gauge reading.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FuelGauge {
    /// LLM calls made in this session so far, the current one included.
    pub(crate) turn: u64,
    /// Tokens in the context of the latest call (prompt + completion).
    pub(crate) ctx_used: u64,
    /// The model's context window in tokens (`0` hides the percentage).
    pub(crate) ctx_max: u64,
    /// Share of prompt tokens served from the provider's cache, `0..=100`.
    pub(crate) cache_hit_pct: f64,
    /// Estimated session cost in USD; `None` when no price is known.
    pub(crate) cost_usd: Option<f64>,
    /// Seconds the agent has spent working in this session (idle time at the
    /// prompt is not counted).
    pub(crate) elapsed_secs: u64,
}

impl fmt::Display for FuelGauge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[gauge turn={} ctx={}",
            self.turn,
            format_tokens(self.ctx_used)
        )?;
        if self.ctx_max > 0 {
            let pct = (self.ctx_used as f64 / self.ctx_max as f64 * 100.0).round();
            write!(f, "/{}({pct:.0}%)", format_tokens(self.ctx_max))?;
        }
        write!(f, " cache={:.0}%", self.cache_hit_pct.clamp(0.0, 100.0))?;
        match self.cost_usd {
            Some(cost) => write!(f, " cost=${}", format_cost(cost))?,
            None => f.write_str(" cost=n/a")?,
        }
        write!(f, " elapsed={}]", format_elapsed(self.elapsed_secs))
    }
}

/// `950`, `42.1k`, `200k`, `1.2M`.
pub(crate) fn format_tokens(n: u64) -> String {
    fn scaled(n: u64, unit: u64, suffix: &str) -> String {
        if n.is_multiple_of(unit) {
            format!("{}{suffix}", n / unit)
        } else {
            let value = format!("{:.1}", n as f64 / unit as f64);
            format!("{}{suffix}", value.trim_end_matches(".0"))
        }
    }
    match n {
        0..=999 => n.to_string(),
        1_000..=999_949 => scaled(n, 1_000, "k"),
        _ => scaled(n, 1_000_000, "M"),
    }
}

/// `0.04`, `12.50`; sub-cent amounts keep four decimals (`0.0031`).
pub(crate) fn format_cost(cost: f64) -> String {
    let cost = cost.max(0.0);
    if cost > 0.0 && cost < 0.01 {
        format!("{cost:.4}")
    } else {
        format!("{cost:.2}")
    }
}

/// `48s`, `5m07s`, `1h02m`.
pub(crate) fn format_elapsed(secs: u64) -> String {
    match secs {
        0..=59 => format!("{secs}s"),
        60..=3_599 => format!("{}m{:02}s", secs / 60, secs % 60),
        _ => format!("{}h{:02}m", secs / 3_600, (secs % 3_600) / 60),
    }
}

/// Estimated cost of token totals: configured prices win, otherwise the
/// provider-reported cost is used when the provider sent one.
pub(crate) fn estimate_cost(
    pricing: Option<&PricingConfig>,
    prompt: u64,
    cached: u64,
    completion: u64,
    reported_cost_usd: f64,
    reported_cost_calls: u64,
) -> Option<f64> {
    match pricing {
        Some(p) => Some(p.cost_usd(prompt, cached, completion)),
        None if reported_cost_calls > 0 => Some(reported_cost_usd),
        None => None,
    }
}

/// What a turn needs to render gauge readings: the session totals as they
/// were when the turn started, plus the model's limits and prices.
#[derive(Debug, Clone, Default)]
pub(crate) struct GaugeContext {
    pub(crate) session: SessionTelemetry,
    pub(crate) ctx_max: u64,
    pub(crate) pricing: Option<PricingConfig>,
}

impl GaugeContext {
    pub(crate) fn new(session: &SessionTelemetry, cfg: &Config) -> Self {
        Self {
            session: session.clone(),
            ctx_max: cfg.context_window_tokens(),
            pricing: cfg.pricing,
        }
    }

    /// The gauge for the current point of a running turn.
    pub(crate) fn reading(
        &self,
        turn: &TurnTelemetry,
        delegate: Option<&DelegateUsage>,
        turn_elapsed: Duration,
    ) -> FuelGauge {
        let s = &self.session;
        let d = delegate.copied().unwrap_or_default();
        let prompt = s.prompt_tokens + turn.prompt_tokens + d.prompt_tokens;
        let cached = s.cached_tokens + turn.cached_tokens + d.cached_tokens;
        let completion = s.completion_tokens + turn.completion_tokens + d.completion_tokens;
        let cache_hit_pct = if prompt == 0 {
            0.0
        } else {
            cached as f64 / prompt as f64 * 100.0
        };
        let ctx_used = if turn.last_context_tokens > 0 {
            turn.last_context_tokens
        } else {
            s.last_context_tokens
        };
        FuelGauge {
            turn: s.llm_turns + turn.llm_turns + d.turns,
            ctx_used,
            ctx_max: self.ctx_max,
            cache_hit_pct,
            cost_usd: estimate_cost(
                self.pricing.as_ref(),
                prompt,
                cached,
                completion,
                s.reported_cost_usd + turn.reported_cost_usd + d.reported_cost_usd,
                s.reported_cost_calls + turn.reported_cost_calls + d.reported_cost_calls,
            ),
            elapsed_secs: (s.active + turn_elapsed).as_secs(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauge_renders_the_documented_single_line_format() {
        let gauge = FuelGauge {
            turn: 6,
            ctx_used: 42_100,
            ctx_max: 200_000,
            cache_hit_pct: 78.2,
            cost_usd: Some(0.04),
            elapsed_secs: 48,
        };
        assert_eq!(
            gauge.to_string(),
            "[gauge turn=6 ctx=42.1k/200k(21%) cache=78% cost=$0.04 elapsed=48s]"
        );
        assert_eq!(gauge.to_string().lines().count(), 1);
    }

    #[test]
    fn gauge_handles_unknown_cost_small_numbers_and_long_sessions() {
        let gauge = FuelGauge {
            turn: 1,
            ctx_used: 950,
            ctx_max: 0,
            cache_hit_pct: 0.0,
            cost_usd: None,
            elapsed_secs: 3_725,
        };
        assert_eq!(
            gauge.to_string(),
            "[gauge turn=1 ctx=950 cache=0% cost=n/a elapsed=1h02m]"
        );

        let gauge = FuelGauge {
            turn: 120,
            ctx_used: 1_250_000,
            ctx_max: 2_000_000,
            cache_hit_pct: 150.0,
            cost_usd: Some(0.0031),
            elapsed_secs: 307,
        };
        assert_eq!(
            gauge.to_string(),
            "[gauge turn=120 ctx=1.2M/2M(63%) cache=100% cost=$0.0031 elapsed=5m07s]"
        );
    }

    #[test]
    fn token_counts_are_compact() {
        assert_eq!(format_tokens(0), "0");
        assert_eq!(format_tokens(999), "999");
        assert_eq!(format_tokens(1_000), "1k");
        assert_eq!(format_tokens(42_100), "42.1k");
        assert_eq!(format_tokens(128_000), "128k");
        assert_eq!(format_tokens(999_960), "1M");
        assert_eq!(format_tokens(1_000_000), "1M");
    }

    #[test]
    fn readings_combine_session_turn_and_delegate_totals() {
        let session = SessionTelemetry {
            prompt_tokens: 1_000,
            cached_tokens: 500,
            completion_tokens: 100,
            llm_turns: 3,
            last_context_tokens: 1_100,
            active: Duration::from_secs(40),
            ..SessionTelemetry::default()
        };
        let ctx = GaugeContext {
            session,
            ctx_max: 10_000,
            pricing: Some(PricingConfig {
                input_per_mtok: 1.0,
                cached_input_per_mtok: Some(0.0),
                output_per_mtok: 10.0,
            }),
        };

        // Before the first call of the turn, the session's last context is used.
        let idle = ctx.reading(&TurnTelemetry::default(), None, Duration::ZERO);
        assert_eq!(idle.turn, 3);
        assert_eq!(idle.ctx_used, 1_100);

        let mut turn = TurnTelemetry::default();
        turn.record(Some(&crate::Usage {
            prompt_tokens: 2_000,
            completion_tokens: 50,
            cached_tokens: Some(1_500),
            ..crate::Usage::default()
        }));
        let delegate = DelegateUsage {
            prompt_tokens: 1_000,
            turns: 2,
            ..DelegateUsage::default()
        };
        let gauge = ctx.reading(&turn, Some(&delegate), Duration::from_secs(8));
        assert_eq!(gauge.turn, 3 + 1 + 2);
        assert_eq!(gauge.ctx_used, 2_050);
        // 2000 cached of 4000 prompt tokens.
        assert_eq!(gauge.cache_hit_pct, 50.0);
        // (4000 - 2000) uncached * $1 + 150 out * $10, per million.
        let cost = gauge.cost_usd.expect("priced");
        assert!((cost - 0.0035).abs() < 1e-12, "{cost}");
        assert_eq!(gauge.elapsed_secs, 48);
    }

    #[test]
    fn provider_reported_cost_is_used_without_configured_prices() {
        assert_eq!(estimate_cost(None, 10, 0, 10, 0.0, 0), None);
        assert_eq!(estimate_cost(None, 10, 0, 10, 0.25, 3), Some(0.25));
        let pricing = PricingConfig {
            input_per_mtok: 1_000_000.0,
            cached_input_per_mtok: None,
            output_per_mtok: 0.0,
        };
        assert_eq!(estimate_cost(Some(&pricing), 2, 1, 9, 0.25, 3), Some(2.0));
    }
}
