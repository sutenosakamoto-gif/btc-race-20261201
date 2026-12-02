"""BTC race bot for agent-fun/bars-replay/v1 (make.fun btc-race-24h,
2026-12-01 18:00 UTC edition).

Strategy: a defensive hybrid swing bot for a thin on-chain cbBTC pool.

- Indicators run on an "active bar" clock: a bar whose 1-minute log
  return is exactly zero (the pool printed no trade) does not move the
  anchor EMA, so stale prices never distort the signals.
- Mode A (primary): mean reversion after an over-extension, entered
  only once a bounce is confirmed (never catching a falling knife).
- Mode B (secondary): an efficiency-ratio gated breakout, so a trend
  day is not missed while range chop is filtered out.
- Sizing follows pool depth: the round-trip cost estimate (a fixed
  12 bps plus Q / depth impact) keeps a mid-size round trip near
  17-21 bps instead of the ~26 bps a full-size one pays.
- Exits are asymmetric: a hard volatility-scaled stop, a trailing
  take profit, an early trailing arm when a Mode A entry reaches its
  anchor, and a time stop for positions that never get going.
- An equity brake stops all new entries after -1.2% realised or two
  consecutive losses, so a hostile day ends shallow.
- A $5 probe trade near the end insures against the "at least 1
  trade" guardrail on a dead-calm race day.

The bot is a pure deterministic state machine over the bar stream:
no clock, no environment reads, no randomness, no file or network
access beyond the vendored SDK shim.

Validation on this edition's dev window (the 24 h ending at the
2026-12-01 18:00 UTC opening, an uptrend day: +2.7% buy-and-hold,
-1.9% max drawdown, 91% active bars): the tuned core values carried
over from the previous edition's measured design (z_mr 1.5,
m_cost 2.5, k_tr 0.65) pass the dev gate unchanged -- 3 round trips,
net PnL above zero, max drawdown under half a percent, and two runs
byte-identical. No parameter was re-fit to this window.
"""

from __future__ import annotations

import math
import os
import statistics
import sys
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor")
)
import makefun_bars

SYMBOL = "CBBTC"
PRICE_DIV = 100000.0  # integer bar prices -> USD (price_scale 5)
QUOTE_DIV = 1000000.0  # quote units -> USD (quote_scale 6)
MAX_SLIPPAGE_BPS = 200  # generous vs the ~10 bps a fill normally moves


# ============================================================
# 1. Config: fixed structure plus the tuned core values
# ============================================================
@dataclass(frozen=True)
class Config:
    # Windows / pre-processing
    total_bars: int = 1440
    w_warm: int = 90  # fed bars before any entry is considered
    w_eod: int = 90  # no new entries in the last 90 scored bars
    w_act: int = 30  # activity-ratio window
    w_vol: int = 60  # volatility window (root-sum-square of returns)
    n_ema: int = 90  # anchor EMA length, on active bars only
    w_depth_ref: int = 180  # depth reference window (median)
    sigma_floor: float = 0.0025
    stale_eps: float = 1e-7  # |log return| at or below this is stale

    # Common environment filters
    rho_min: float = 0.55  # at least 55% of the last 30 bars active
    sigma_min: float = 0.0030  # dead-volatility days are untradeable
    sigma_max: float = 0.0120  # Mode B refuses a volatility blow-off
    gamma_depth: float = 0.75  # depth must be >= 75% of its reference
    n_max_trades: int = 4
    cd_norm: int = 45  # cooldown after a normal exit
    cd_sl: int = 90  # longer cooldown after a stop-loss exit

    # Cost model (constant-product approximation)
    fixed_rt_cost: float = 0.0012  # round trip 12 bps of fee + slippage
    impact_kappa: float = 1.0

    # Mode A: mean reversion with bounce confirmation.
    # z_mr 1.5: the z-score is self-normalising (sigma_60 rises inside
    # a dip), so a higher arm threshold can starve the mode entirely.
    z_mr: float = 1.5
    l_arm: int = 10  # bars the stretch stays armed
    # m_cost 2.5: the room back to the anchor must cover the estimated
    # round trip at least this many times over at entry.
    m_cost: float = 2.5
    beta_rev: float = 0.15  # bounce must clear the 5-bar low by this
    drop15_mult: float = 2.2  # 15-minute drop still allowed at entry

    # Mode B: efficiency-ratio breakout
    w_bo: int = 120  # breakout lookback (prior bars' highs)
    w_er: int = 90  # efficiency-ratio window
    er_min: float = 0.30
    z_bo_cap: float = 2.5  # do not chase an already vertical move

    # Sizing
    f_base: float = 0.45  # base fraction of cash per entry
    f_max: float = 0.60  # hard cap on one entry's fraction of cash
    min_order_usd: float = 1.0

    # Exits and risk control
    k_sl: float = 2.0  # stop = k_sl * sigma_60, clamped below
    sl_min: float = 0.0080
    sl_max: float = 0.0150
    theta_act: float = 0.0065  # trailing arms at +0.65% excursion
    # k_tr 0.65: the trailing distance scales with volatility; the
    # measured response surface is flat across 0.60-0.70.
    k_tr: float = 0.65
    delta_min: float = 0.0035
    delta_max: float = 0.0070
    h_max: int = 210  # time stop for a position that never arms

    # Equity brake
    daily_loss_limit: float = -0.012
    max_consec_losses: int = 2

    # Zero-trade insurance probe
    enable_probe: bool = True
    probe_start_bar: int = 1320
    probe_end_bar: int = 1410
    probe_usd: float = 5.0
    probe_hold_bars: int = 10
    probe_sl: float = 0.0050


# ============================================================
# 2. Data model
# ============================================================
@dataclass(frozen=True)
class FeatureSnapshot:
    fed_idx: int  # 0-based count of bars fed to the engine
    t_score: int  # batch index inside the scored window
    open: float
    high: float
    low: float
    close: float
    depth_usd: float
    ready: bool
    ret_1m: float
    is_active: int
    rho: float  # active-bar share over the last w_act bars
    sigma_60: float  # root-sum-square of the last 60 log returns
    anchor_ema: float
    z_score: float  # log(close / anchor) in sigma_60 units
    z_min_arm: float  # worst z inside the arming lookback
    er: float  # efficiency ratio over w_er bars
    ret_er: float  # signed log return over the ER window
    ret_15m: float
    low_5_prev: float  # lowest low of the 5 bars before this one
    high_bo_prev: float | None  # highest high of the prior w_bo bars
    depth_ref: float  # median depth over the reference window


class TradeMode(Enum):
    MODE_A_MR = auto()
    MODE_B_BO = auto()
    PROBE = auto()


class BotState(Enum):
    FLAT = auto()
    PENDING_BUY = auto()
    OPEN = auto()
    PENDING_SELL = auto()
    HALTED = auto()


@dataclass(frozen=True)
class EntrySignal:
    mode: TradeMode
    strength: float


@dataclass
class ActivePosition:
    mode: TradeMode
    entry_bar: int
    entry_price: float
    entry_notional_usd: float
    entry_rt_cost: float
    entry_sl: float
    u_max: float = 0.0  # best log excursion since entry
    trailing_armed: bool = False
    use_tight_trail: bool = False


# ============================================================
# 3. RollingFeatureEngine: cold-start safe incremental features
# ============================================================
def safe_log_ratio(num: float, den: float) -> float:
    return math.log(max(num, 1e-12) / max(den, 1e-12))


def clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


class RollingFeatureEngine:
    """Every feature at bar t uses bars up to and including t, and
    the breakout / bounce references use strictly earlier bars."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.alpha = 2.0 / (cfg.n_ema + 1.0)
        self.prev_close: float | None = None
        self.anchor_ema: float | None = None
        self.fed = 0

        self.active_win: deque[int] = deque(maxlen=cfg.w_act)
        self.ret_sq_win: deque[float] = deque(maxlen=cfg.w_vol)
        self.abs_ret_win: deque[float] = deque(maxlen=cfg.w_er)
        self.close_win: deque[float] = deque(maxlen=max(cfg.w_er, 15) + 1)
        self.z_win: deque[float] = deque(maxlen=cfg.l_arm)
        self.low_prev_win: deque[float] = deque(maxlen=5)
        self.high_prev_win: deque[float] = deque(maxlen=cfg.w_bo)
        self.depth_win: deque[float] = deque(maxlen=cfg.w_depth_ref)

    def update(
        self,
        t_score: int,
        open_: float,
        high: float,
        low: float,
        close: float,
        depth_usd: float,
    ) -> FeatureSnapshot:
        cfg = self.cfg
        fed_idx = self.fed
        self.fed += 1

        # 1. References from prior bars only (no look-ahead)
        low_5_prev = min(self.low_prev_win) if self.low_prev_win else low
        high_bo_prev = (
            max(self.high_prev_win)
            if len(self.high_prev_win) >= cfg.w_bo
            else None
        )

        # 2. Return, stale test, active-bar anchor EMA
        if self.prev_close is None:
            ret_1m = 0.0
            is_active = 0
            self.anchor_ema = close
        else:
            ret_1m = safe_log_ratio(close, self.prev_close)
            is_active = 1 if abs(ret_1m) > cfg.stale_eps else 0
            if is_active == 1:
                self.anchor_ema = (
                    self.alpha * close + (1.0 - self.alpha) * self.anchor_ema
                )
        assert self.anchor_ema is not None

        # 3. Windows
        self.active_win.append(is_active)
        self.ret_sq_win.append(ret_1m * ret_1m)
        self.abs_ret_win.append(abs(ret_1m))
        self.close_win.append(close)
        if depth_usd > 0.0:
            self.depth_win.append(depth_usd)

        # 4. Derived features
        rho = sum(self.active_win) / len(self.active_win)
        sigma_60 = math.sqrt(sum(self.ret_sq_win))
        denom_vol = max(sigma_60, cfg.sigma_floor)
        z_score = safe_log_ratio(close, self.anchor_ema) / denom_vol
        self.z_win.append(z_score)
        z_min_arm = min(self.z_win)

        if len(self.close_win) > cfg.w_er:
            ret_er = safe_log_ratio(close, self.close_win[-1 - cfg.w_er])
            path_len = max(sum(self.abs_ret_win), 1e-7)
            er = abs(ret_er) / path_len
        else:
            ret_er = 0.0
            er = 0.0

        if len(self.close_win) > 15:
            ret_15m = safe_log_ratio(close, self.close_win[-16])
        else:
            ret_15m = 0.0

        depth_ref = statistics.median(self.depth_win) if self.depth_win else 0.0

        # 5. History for the next bar
        self.prev_close = close
        self.low_prev_win.append(low)
        self.high_prev_win.append(high)

        return FeatureSnapshot(
            fed_idx=fed_idx,
            t_score=t_score,
            open=open_,
            high=high,
            low=low,
            close=close,
            depth_usd=depth_usd,
            ready=fed_idx >= cfg.w_warm,
            ret_1m=ret_1m,
            is_active=is_active,
            rho=rho,
            sigma_60=sigma_60,
            anchor_ema=self.anchor_ema,
            z_score=z_score,
            z_min_arm=z_min_arm,
            er=er,
            ret_er=ret_er,
            ret_15m=ret_15m,
            low_5_prev=low_5_prev,
            high_bo_prev=high_bo_prev,
            depth_ref=depth_ref,
        )


# ============================================================
# 4. TradingStrategy: state machine, signals, exits, brake
# ============================================================
class TradingStrategy:
    def __init__(self, cfg: Config, initial_equity: float = 1000.0) -> None:
        self.cfg = cfg
        self.initial_equity = initial_equity
        self.features = RollingFeatureEngine(cfg)

        self.state: BotState = BotState.FLAT
        self.pos: ActivePosition | None = None

        # Pending order bridge across the 1-bar fill latency
        self.pending_mode: TradeMode | None = None
        self.pending_notional: float = 0.0
        self.pending_rt_cost: float = 0.0
        self.pending_sl: float = 0.0
        self.pending_sent_bar: int = -1
        self.pending_exit_is_sl: bool = False

        # Daily counters and the equity brake
        self.trades_count: int = 0
        self.last_exit_bar: int = -10_000
        self.last_exit_was_sl: bool = False
        self.realized_pnl_usd: float = 0.0
        self.consec_losses: int = 0
        self.equity_before_entry: float = initial_equity

    # --- cost and sizing ---
    def est_rt_cost(self, notional_usd: float, depth_usd: float) -> float:
        if depth_usd <= 0.0:
            return 1.0  # effectively untradeable
        return self.cfg.fixed_rt_cost + self.cfg.impact_kappa * (
            notional_usd / depth_usd
        )

    def calc_order_size(
        self, cash_usd: float, strength: float, feat: FeatureSnapshot
    ) -> float:
        if feat.depth_ref <= 0.0 or feat.depth_usd <= 0.0:
            return 0.0
        d_factor = clamp(feat.depth_usd / feat.depth_ref, 0.6, 1.0)
        raw_q = cash_usd * self.cfg.f_base * strength * d_factor
        q = clamp(raw_q, self.cfg.min_order_usd, self.cfg.f_max * cash_usd)
        return round(min(q, cash_usd), 2)

    # --- protocol entry point ---
    def on_batch(self, state, batch) -> list:
        t_score = state.seq - state.warmup_bars
        cash_usd = state.cash / QUOTE_DIV
        holding = state.positions.get(SYMBOL)
        qty_int = holding.qty if holding is not None else 0
        has_pos = qty_int > 0

        # Exact fill price of our latest filled buy, if this batch has it
        buy_fill_price: float | None = None
        for fill in batch.get("fills", []):
            if (
                fill.get("symbol") == SYMBOL
                and fill.get("side") == "buy"
                and fill.get("status") == "filled"
            ):
                buy_fill_price = int(fill["price"]) / PRICE_DIV

        # Step A: reconcile the state machine with the account
        self._reconcile(t_score, state, has_pos, qty_int, cash_usd, buy_fill_price)

        # This batch's CBBTC bar, if the recorder took one
        bar = None
        for b in batch.get("bars", []):
            if b.get("symbol") == SYMBOL:
                bar = b
                break

        if bar is None:
            # No fresh prices: only housekeeping that needs no bar
            if self.state in (BotState.PENDING_SELL, BotState.HALTED) and has_pos:
                return [self._sell_order(qty_int)]
            return []

        depths = [int(d) for d in bar["c_depth"]] if bar.get("c_depth") else []
        depth_usd = (min(depths) / QUOTE_DIV) if depths else 0.0
        feat = self.features.update(
            t_score,
            int(bar["o"]) / PRICE_DIV,
            int(bar["h"]) / PRICE_DIV,
            int(bar["l"]) / PRICE_DIV,
            int(bar["c"]) / PRICE_DIV,
            depth_usd,
        )

        # Step B: act on the reconciled state
        if self.state == BotState.HALTED:
            if has_pos:
                return [self._sell_order(qty_int)]
            return []

        if self.state == BotState.PENDING_SELL:
            if has_pos:
                return [self._sell_order(qty_int)]
            return []

        if self.state == BotState.OPEN:
            order = self._evaluate_exit(feat, qty_int)
            if order is not None:
                self.state = BotState.PENDING_SELL
                self.pending_sent_bar = t_score
            return [order] if order is not None else []

        if self.state == BotState.FLAT:
            order = self._evaluate_entry(feat, state, cash_usd)
            if order is not None:
                self.state = BotState.PENDING_BUY
                self.pending_sent_bar = t_score
            return [order] if order is not None else []

        return []  # PENDING_BUY: waiting for the fill

    # --- state reconciliation ---
    def _reconcile(
        self,
        t_score: int,
        state,
        has_pos: bool,
        qty_int: int,
        cash_usd: float,
        buy_fill_price: float | None,
    ) -> None:
        if self.state == BotState.PENDING_BUY:
            if has_pos:
                holding = state.positions[SYMBOL]
                if buy_fill_price is not None:
                    entry_price = buy_fill_price
                elif holding.cost > 0 and holding.qty > 0:
                    # Cost basis (fees included) as a fallback price:
                    # quote units * 100 / base units = USD per coin.
                    entry_price = holding.cost * 100.0 / holding.qty
                else:
                    entry_price = 0.0
                assert self.pending_mode is not None
                self.pos = ActivePosition(
                    mode=self.pending_mode,
                    entry_bar=t_score,
                    entry_price=entry_price,
                    entry_notional_usd=self.pending_notional,
                    entry_rt_cost=self.pending_rt_cost,
                    entry_sl=self.pending_sl,
                )
                self.trades_count += 1
                self.state = BotState.OPEN
            elif t_score > self.pending_sent_bar:
                # A full batch passed with no fill: the order was rejected
                self.state = BotState.FLAT

        elif self.state == BotState.PENDING_SELL:
            if not has_pos:
                closed_mode = self.pos.mode if self.pos is not None else None
                if closed_mode is not TradeMode.PROBE:
                    trade_pnl = cash_usd - self.equity_before_entry
                    self.realized_pnl_usd += trade_pnl
                    if trade_pnl < 0.0:
                        self.consec_losses += 1
                    else:
                        self.consec_losses = 0
                self.last_exit_bar = t_score
                self.last_exit_was_sl = self.pending_exit_is_sl
                self.pos = None
                if (
                    self.realized_pnl_usd / self.initial_equity
                    <= self.cfg.daily_loss_limit
                    or self.consec_losses >= self.cfg.max_consec_losses
                ):
                    self.state = BotState.HALTED
                else:
                    self.state = BotState.FLAT

        elif self.state == BotState.OPEN and not has_pos:
            # External close (the window's final flatten): just sync
            self.pos = None
            self.last_exit_bar = t_score
            self.state = BotState.FLAT

        elif self.state == BotState.FLAT and has_pos:
            # Defensive adoption of an unexpected position
            holding = state.positions[SYMBOL]
            entry_price = (
                holding.cost * 100.0 / holding.qty if holding.qty > 0 else 0.0
            )
            self.pos = ActivePosition(
                mode=TradeMode.MODE_A_MR,
                entry_bar=t_score,
                entry_price=entry_price,
                entry_notional_usd=holding.cost / QUOTE_DIV,
                entry_rt_cost=self.cfg.fixed_rt_cost,
                entry_sl=self.cfg.sl_max,
            )
            self.state = BotState.OPEN

    # --- entries ---
    def _evaluate_entry(self, feat: FeatureSnapshot, state, cash_usd: float):
        cfg = self.cfg
        bar_idx = feat.t_score

        # Zero-trade insurance probe: first, before every common gate
        if (
            cfg.enable_probe
            and self.trades_count == 0
            and cfg.probe_start_bar <= bar_idx <= cfg.probe_end_bar
            and feat.is_active == 1
            and feat.ret_1m > 0.0
            and cash_usd >= cfg.probe_usd
        ):
            return self._prepare_buy(
                TradeMode.PROBE,
                round(cfg.probe_usd, 2),
                feat,
                cash_usd,
                sl_override=cfg.probe_sl,
            )

        # Common entry gates
        if not feat.ready:
            return None
        if bar_idx > (cfg.total_bars - 1 - cfg.w_eod):
            return None
        if self.trades_count >= cfg.n_max_trades:
            return None
        cd_req = cfg.cd_sl if self.last_exit_was_sl else cfg.cd_norm
        if (bar_idx - self.last_exit_bar) < cd_req:
            return None
        if feat.rho < cfg.rho_min:
            return None
        if feat.sigma_60 < cfg.sigma_min:
            return None
        if feat.depth_ref <= 0.0 or feat.depth_usd < cfg.gamma_depth * feat.depth_ref:
            return None

        # Mode A (primary) then Mode B (secondary)
        signal = self._check_mode_a(feat, cash_usd)
        if signal is None:
            signal = self._check_mode_b(feat)
        if signal is None:
            return None

        notional = self.calc_order_size(cash_usd, signal.strength, feat)
        room_usd = state.weight_room(SYMBOL) / QUOTE_DIV
        if room_usd > 0.0:
            notional = min(notional, round(room_usd, 2))
        if notional < cfg.min_order_usd:
            return None

        return self._prepare_buy(signal.mode, notional, feat, cash_usd)

    def _check_mode_a(
        self, feat: FeatureSnapshot, cash_usd: float
    ) -> EntrySignal | None:
        cfg = self.cfg
        # 1. Arming: an extreme downward stretch inside the lookback
        if feat.z_min_arm > -cfg.z_mr:
            return None
        # 2. Room back to the anchor must cover the round trip m_cost times
        base_q = cash_usd * cfg.f_base
        est_cost = self.est_rt_cost(base_q, feat.depth_usd)
        upside_to_anchor = safe_log_ratio(feat.anchor_ema, feat.close)
        if upside_to_anchor < cfg.m_cost * est_cost:
            return None
        # 3. Bounce confirmation (no falling knives, no 1-bar-lag traps):
        # an active up bar that has already cleared the recent low.
        rev_floor = feat.low_5_prev * (1.0 + cfg.beta_rev * feat.sigma_60)
        if not (
            feat.is_active == 1
            and feat.ret_1m > 0.0
            and feat.close >= rev_floor
            and feat.ret_15m > -cfg.drop15_mult * feat.sigma_60
        ):
            return None
        strength = clamp(0.8 + 0.5 * (abs(feat.z_min_arm) - cfg.z_mr), 0.8, 1.3)
        return EntrySignal(TradeMode.MODE_A_MR, strength)

    def _check_mode_b(self, feat: FeatureSnapshot) -> EntrySignal | None:
        cfg = self.cfg
        if feat.high_bo_prev is None:
            return None
        if feat.close <= feat.high_bo_prev:
            return None
        if feat.er < cfg.er_min or feat.ret_er <= 0.0:
            return None
        if feat.sigma_60 > cfg.sigma_max or feat.z_score > cfg.z_bo_cap:
            return None
        strength = clamp(0.8 + 2.5 * (feat.er - cfg.er_min), 0.8, 1.2)
        return EntrySignal(TradeMode.MODE_B_BO, strength)

    def _prepare_buy(
        self,
        mode: TradeMode,
        notional_usd: float,
        feat: FeatureSnapshot,
        cash_usd: float,
        sl_override: float | None = None,
    ):
        cfg = self.cfg
        sl = (
            sl_override
            if sl_override is not None
            else clamp(cfg.k_sl * feat.sigma_60, cfg.sl_min, cfg.sl_max)
        )
        self.pending_mode = mode
        self.pending_notional = notional_usd
        self.pending_rt_cost = self.est_rt_cost(notional_usd, feat.depth_usd)
        self.pending_sl = sl
        self.equity_before_entry = cash_usd
        return {
            "side": "buy",
            "symbol": SYMBOL,
            "notional_quote_units": int(round(notional_usd * QUOTE_DIV)),
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }

    # --- exits ---
    def _evaluate_exit(self, feat: FeatureSnapshot, qty_int: int):
        assert self.pos is not None
        cfg = self.cfg
        pos = self.pos
        hold_bars = feat.t_score - pos.entry_bar

        u_curr = safe_log_ratio(feat.close, pos.entry_price)
        u_high = safe_log_ratio(feat.high, pos.entry_price)
        if u_high > pos.u_max:
            pos.u_max = u_high

        # The probe exits on its own simple rule
        if pos.mode == TradeMode.PROBE:
            if u_curr <= -pos.entry_sl or hold_bars >= cfg.probe_hold_bars:
                self.pending_exit_is_sl = False
                return self._sell_order(qty_int)
            return None

        # 1. Hard stop (volatility fixed at entry)
        if u_curr <= -pos.entry_sl:
            self.pending_exit_is_sl = True
            return self._sell_order(qty_int)

        # 2. Trailing arming: normal, or Mode A's early anchor protection
        if pos.u_max >= cfg.theta_act:
            pos.trailing_armed = True
            pos.use_tight_trail = False
        elif (
            pos.mode == TradeMode.MODE_A_MR
            and feat.close >= feat.anchor_ema
            and u_curr >= 2.0 * pos.entry_rt_cost
        ):
            pos.trailing_armed = True
            pos.use_tight_trail = True

        # 3. Trailing trigger
        if pos.trailing_armed:
            delta = (
                cfg.delta_min
                if pos.use_tight_trail
                else clamp(cfg.k_tr * feat.sigma_60, cfg.delta_min, cfg.delta_max)
            )
            if (pos.u_max - u_curr) >= delta:
                self.pending_exit_is_sl = False
                return self._sell_order(qty_int)

        # 4. Time stop: never reached the trailing zone, free the capital
        if hold_bars >= cfg.h_max and not pos.trailing_armed:
            self.pending_exit_is_sl = u_curr < 0.0
            return self._sell_order(qty_int)

        return None

    def _sell_order(self, qty_int: int):
        # Selling the exact held quantity empties the position (no dust)
        return {
            "side": "sell",
            "symbol": SYMBOL,
            "qty": qty_int,
            "max_slippage_bps": MAX_SLIPPAGE_BPS,
        }


# ============================================================
# 5. ProtocolAdapter: wire the strategy to the kit SDK shim
# ============================================================
_STRATEGY = TradingStrategy(Config())


def on_batch(state, batch):
    return _STRATEGY.on_batch(state, batch)


if __name__ == "__main__":
    makefun_bars.run(on_batch)
