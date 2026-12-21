// Python Strategy Types

export interface PythonStrategy {
  id: string
  name: string
  file_name: string
  exchange: string
  status: 'stopped' | 'running' | 'error' | 'scheduled' | 'paused' | 'manually_stopped'
  status_message?: string
  process_id: number | null
  last_started: string | null
  last_stopped: string | null
  error_message: string | null
  is_scheduled: boolean
  manually_stopped?: boolean
  schedule_start_time: string | null
  schedule_stop_time: string | null
  schedule_days: string[]
  created_at: string
  updated_at: string
}

export interface PythonStrategyContent {
  id: string
  name: string
  file_name: string
  content: string
  line_count: number
  size_kb: number
  last_modified: string
}

export interface LogFile {
  name: string
  path: string
  size_kb: number
  last_modified: string
}

export interface LogContent {
  content: string
  lines: number
  size_kb: number
  last_updated: string
}

export interface EnvironmentVariables {
  regular: Record<string, string>
  secure: Record<string, string>
}

export interface ScheduleConfig {
  start_time: string
  /** Null for a crypto strategy that runs 24/7 and is never stopped. */
  stop_time: string | null
  days: string[]
  exchange?: string
}

// Exchanges that drive the strategy's calendar/holiday awareness in /python.
// The session window shown against each one is served by /python/api/exchanges
// from the market calendar DB, so an exchange timing change (SEBI moving the
// F&O close to 15:40, or an admin edit under /admin/timings) reaches this
// dropdown with no code change. Per-date overrides (partial holidays, Muhurat
// sessions) are applied by the backend scheduler from the same DB.
export interface StrategyExchange {
  value: string
  label: string
  /** Descriptive segment name, e.g. 'NSE F&O'. Null for CRYPTO. */
  description: string | null
  /** Session open as HH:MM IST. Null for 24/7 exchanges. */
  start_time: string | null
  /** Session close as HH:MM IST. Null for 24/7 exchanges. */
  end_time: string | null
  /** Human-readable window, e.g. '09:15-15:40' or '24/7'. */
  window: string | null
  is_24x7: boolean
}

/** The exchanges the broker trades, and the one a new strategy starts on. */
export interface StrategyExchangeList {
  exchanges: StrategyExchange[]
  default: string
}

// Shown only until /python/api/exchanges responds. Deliberately carries no
// timings: a stale hardcoded window is worse than none, and the real values
// arrive a moment later.
export const FALLBACK_STRATEGY_EXCHANGES: StrategyExchange[] = [
  { value: 'NSE', label: 'NSE — Equity', description: 'Equity' },
  { value: 'BSE', label: 'BSE — Equity', description: 'Equity' },
  { value: 'NFO', label: 'NFO — NSE F&O', description: 'NSE F&O' },
  { value: 'BFO', label: 'BFO — BSE F&O', description: 'BSE F&O' },
  { value: 'CDS', label: 'CDS — NSE Currency', description: 'NSE Currency' },
  { value: 'BCD', label: 'BCD — BSE Currency', description: 'BSE Currency' },
  { value: 'MCX', label: 'MCX — Commodity', description: 'Commodity' },
  { value: 'NCO', label: 'NCO — NSE Commodity', description: 'NSE Commodity' },
  { value: 'CRYPTO', label: 'CRYPTO — 24/7', description: null },
].map((e) => ({
  ...e,
  start_time: null,
  end_time: null,
  window: e.value === 'CRYPTO' ? '24/7' : null,
  is_24x7: e.value === 'CRYPTO',
}))

export const CRYPTO_EXCHANGE_VALUE = 'CRYPTO'

export interface MasterContractStatus {
  ready: boolean
  message: string
  last_updated: string | null
}

export const SCHEDULE_DAYS = [
  { value: 'mon', label: 'Monday' },
  { value: 'tue', label: 'Tuesday' },
  { value: 'wed', label: 'Wednesday' },
  { value: 'thu', label: 'Thursday' },
  { value: 'fri', label: 'Friday' },
  { value: 'sat', label: 'Saturday' },
  { value: 'sun', label: 'Sunday' },
] as const

export const STATUS_COLORS: Record<string, string> = {
  running: 'bg-green-500',
  stopped: 'bg-gray-500',
  error: 'bg-red-500',
  scheduled: 'bg-blue-500',
  paused: 'bg-yellow-500',
  manually_stopped: 'bg-orange-500',
}

export const STATUS_LABELS: Record<string, string> = {
  running: 'Running',
  stopped: 'Stopped',
  error: 'Error',
  scheduled: 'Scheduled',
  paused: 'Paused',
  manually_stopped: 'Manual Stop',
}

export type BacktestDataSource = 'api' | 'db'

export interface StrategyBacktestInfo {
  can_backtest: boolean
  reason: string | null
  strategy_name: string
  symbol: string
  exchange: string
  product: string
  interval: string
  quantity: number
  lots: number | null
  sides: 'long' | 'short' | 'both'
  stop_loss_pct: number | null
  stop_loss_points: number | null
  target_pct: number | null
  target_points: number | null
  trail_pct: number | null
  trail_points: number | null
  entry_start: string | null
  entry_end: string | null
  square_off: string | null
  max_loss_per_day: number | null
  max_trades_per_day: number | null
  capital: number
  backtest_days: number
  default_source: BacktestDataSource
}

export interface BacktestRunRequest {
  source: BacktestDataSource
  days?: number
  start_date?: string
  end_date?: string
  capital?: number
}

export interface BacktestTrade {
  entry_time: string
  exit_time: string
  side: 'BUY' | 'SELL'
  quantity: number
  entry: number
  exit: number
  gross_pnl: number
  charges: number
  net_pnl: number
  reason: string
}

export interface BacktestEquityPoint {
  time: number
  timestamp: string
  equity: number
  drawdown_pct: number
}

export interface StrategyBacktestResult {
  strategy_name: string
  symbol: string
  exchange: string
  product: string
  interval: string
  quantity: number
  sides: 'long' | 'short' | 'both'
  bars_count: number
  start_date: string
  end_date: string
  source: BacktestDataSource
  capital: number
  end_equity: number
  gross_pnl: number
  total_charges: number
  net_pnl: number
  return_pct: number
  buy_and_hold_pct: number
  total_trades: number
  winning_trades: number
  losing_trades: number
  win_rate_pct: number
  profit_factor: number | null
  avg_win: number
  avg_loss: number
  largest_win: number
  largest_loss: number
  max_drawdown_pct: number
  exposure_pct: number
  exit_reasons: Record<string, number>
  lookahead_warning: string | null
  trades: BacktestTrade[]
  equity_curve: BacktestEquityPoint[]
}
