import { AlertTriangle, ArrowLeft, Download, FileCode, Play } from 'lucide-react'
import { createChart } from 'openalgo-charts'
import { useEffect, useEffectEvent, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router'
import { pythonStrategyApi } from '@/api/python-strategy'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { buildChartTheme } from '@/lib/trading/chartTheme'
import { formatDate, formatDateTimeIst, formatIndian, money } from '@/lib/trading/format'
import { fade, returnColors } from '@/lib/trading/returnTone'
import { cn } from '@/lib/utils'
import { useThemeStore } from '@/stores/themeStore'
import type {
  BacktestDataSource,
  BacktestEquityPoint,
  StrategyBacktestInfo,
  StrategyBacktestResult,
} from '@/types/python-strategy'

type RangePreset = '30' | '60' | '90' | '180' | 'custom'

function todayIsoIst(): string {
  const istMs = Date.now() + 330 * 60 * 1000
  return new Date(istMs).toISOString().slice(0, 10)
}

function subtractDaysIso(endIso: string, days: number): string {
  const base = new Date(`${endIso}T00:00:00Z`).getTime()
  return new Date(base - days * 86_400_000).toISOString().slice(0, 10)
}

function signedRupees(value: number): string {
  if (value > 0) return `+₹${money(value)}`
  if (value < 0) return `-₹${money(value)}`
  return `₹${money(0)}`
}

function signedPercent(value: number): string {
  if (value > 0) return `+${formatIndian(value, 2)}%`
  if (value < 0) return `${formatIndian(value, 2)}%`
  return '0.00%'
}

function pnlToneClass(value: number): string {
  if (value > 0) return 'text-profit'
  if (value < 0) return 'text-loss'
  return 'text-foreground'
}

function formatRuleValue(pct: number | null, pts: number | null): string {
  if (pts !== null) return `${formatIndian(pts, 2)} pts`
  if (pct !== null) return `${formatIndian(pct, 2)}%`
  return 'Off'
}

function extractErrorMessage(error: unknown, fallback: string): string {
  const err = error as { response?: { data?: { message?: string } }; message?: string }
  return err.response?.data?.message || err.message || fallback
}

function EquityCurveChart({
  points,
  kind,
  netPositive,
}: {
  points: BacktestEquityPoint[]
  kind: 'equity' | 'drawdown'
  netPositive: boolean
}) {
  const holderRef = useRef<HTMLDivElement>(null)
  const [readout, setReadout] = useState<{ label: string; value: string } | null>(null)
  const { mode, appMode } = useThemeStore()

  useEffect(() => {
    const el = holderRef.current
    if (!el || points.length === 0) return

    const dark = mode === 'dark' || appMode === 'analyzer'
    const palette = returnColors(dark)
    const stroke = kind === 'drawdown' ? palette.down : netPositive ? palette.up : palette.down
    const chart = createChart(el, { theme: buildChartTheme(mode, appMode) })
    const series = chart.addSeries('area', {
      style: {
        color: stroke,
        lineWidth: 2,
        topColor: fade(stroke, 0.2),
        bottomColor: fade(stroke, 0),
      },
    })

    series.setData(
      points.map((pt) => {
        const val = kind === 'equity' ? pt.equity : pt.drawdown_pct
        return { time: pt.time, value: val, close: val }
      })
    )
    chart.timeScale.fitContent(points.length)

    chart.subscribeCrosshairMove((event) => {
      const idx = event.index
      if (idx === null || idx < 0 || idx >= points.length) {
        setReadout(null)
        return
      }
      const pt = points[idx]
      if (!pt) return
      setReadout({
        label: formatDateTimeIst(pt.time * 1000),
        value: kind === 'equity' ? `₹${money(pt.equity)}` : `${formatIndian(pt.drawdown_pct, 2)}%`,
      })
    })

    return () => chart.destroy()
  }, [points, kind, netPositive, mode, appMode])

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="text-muted-foreground">
          {kind === 'equity' ? 'Account equity (₹)' : 'Underwater drawdown (%)'}
        </span>
        {readout && (
          <span className="tabular-nums text-foreground">
            {readout.value} <span className="text-muted-foreground">({readout.label} IST)</span>
          </span>
        )}
      </div>
      <div ref={holderRef} style={{ height: 280 }} />
    </div>
  )
}

function KpiTile({
  label,
  value,
  sub,
  valueClassName,
  title,
}: {
  label: string
  value: string
  sub?: string
  valueClassName?: string
  title?: string
}) {
  return (
    <Card>
      <CardContent className="p-4">
        <div className="text-xs font-medium text-muted-foreground">{label}</div>
        <div
          className={cn('mt-1 text-2xl font-semibold tabular-nums', valueClassName)}
          title={title}
        >
          {value}
        </div>
        {sub && <div className="mt-1 text-xs text-muted-foreground tabular-nums">{sub}</div>}
      </CardContent>
    </Card>
  )
}

export default function BacktestPythonStrategy() {
  const { strategyId } = useParams<{ strategyId: string }>()
  const navigate = useNavigate()

  const [info, setInfo] = useState<StrategyBacktestInfo | null>(null)
  const [loadingInfo, setLoadingInfo] = useState(true)
  const [infoError, setInfoError] = useState<string | null>(null)

  const [preset, setPreset] = useState<RangePreset>('60')
  const [startDate, setStartDate] = useState(() => subtractDaysIso(todayIsoIst(), 60))
  const [endDate, setEndDate] = useState(() => todayIsoIst())
  const [source, setSource] = useState<BacktestDataSource>('api')
  const [capitalInput, setCapitalInput] = useState('100000')

  const [running, setRunning] = useState(false)
  const [runError, setRunError] = useState<string | null>(null)
  const [result, setResult] = useState<StrategyBacktestResult | null>(null)

  const applyInitialDefaults = useEffectEvent((loaded: StrategyBacktestInfo) => {
    const endIso = todayIsoIst()
    const days = loaded.backtest_days || 60
    const matchingPreset: RangePreset =
      days === 30 ? '30' : days === 60 ? '60' : days === 90 ? '90' : days === 180 ? '180' : 'custom'
    setPreset(matchingPreset)
    setEndDate(endIso)
    setStartDate(subtractDaysIso(endIso, days))
    setSource(loaded.default_source)
    setCapitalInput(String(Math.round(loaded.capital)))
  })

  useEffect(() => {
    if (!strategyId) {
      navigate('/python')
      return
    }
    let cancelled = false
    setLoadingInfo(true)
    setInfoError(null)
    setResult(null)
    setRunError(null)

    pythonStrategyApi
      .getBacktestInfo(strategyId)
      .then((data) => {
        if (cancelled) return
        setInfo(data)
        applyInitialDefaults(data)
      })
      .catch((err: unknown) => {
        if (cancelled) return
        setInfoError(
          extractErrorMessage(
            err,
            'Could not load strategy details. Return to Python strategies and try again.'
          )
        )
      })
      .finally(() => {
        if (!cancelled) setLoadingInfo(false)
      })

    return () => {
      cancelled = true
    }
  }, [strategyId, navigate])

  const handlePresetChange = (next: RangePreset) => {
    setPreset(next)
    if (next !== 'custom') {
      const endIso = todayIsoIst()
      setEndDate(endIso)
      setStartDate(subtractDaysIso(endIso, Number(next)))
    }
  }

  const handleRunBacktest = async (event: React.FormEvent) => {
    event.preventDefault()
    if (!strategyId || !info?.can_backtest || running) return

    const parsedCapital = Number(capitalInput)
    if (!Number.isFinite(parsedCapital) || parsedCapital <= 0) {
      setRunError('Enter a positive starting capital in rupees before running the backtest.')
      return
    }
    if (!startDate || !endDate || startDate > endDate) {
      setRunError('Choose a start date on or before the end date.')
      return
    }

    try {
      setRunning(true)
      setRunError(null)
      const data = await pythonStrategyApi.runBacktest(strategyId, {
        source,
        start_date: startDate,
        end_date: endDate,
        capital: parsedCapital,
      })
      setResult(data)
    } catch (err: unknown) {
      setRunError(
        extractErrorMessage(
          err,
          'Backtest could not complete. Check your broker session or Historify data and try again.'
        )
      )
    } finally {
      setRunning(false)
    }
  }

  const handleDownloadCsv = () => {
    if (!result || result.trades.length === 0) return
    const header = 'entry_time,exit_time,side,quantity,entry,exit,gross_pnl,charges,net_pnl,reason'
    const rows = result.trades.map((t) =>
      [
        t.entry_time,
        t.exit_time,
        t.side,
        t.quantity,
        t.entry.toFixed(2),
        t.exit.toFixed(2),
        t.gross_pnl.toFixed(2),
        t.charges.toFixed(2),
        t.net_pnl.toFixed(2),
        `"${t.reason.replace(/"/g, '""')}"`,
      ].join(',')
    )
    const blob = new Blob([[header, ...rows].join('\n')], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `${result.symbol.toLowerCase()}_${strategyId}_trades.csv`
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
    URL.revokeObjectURL(url)
  }

  if (loadingInfo) {
    return (
      <div className="container mx-auto py-6 space-y-6">
        <Skeleton className="h-9 w-48" />
        <Skeleton className="h-44 w-full" />
        <div className="grid gap-4 md:grid-cols-3">
          <Skeleton className="h-24" />
          <Skeleton className="h-24" />
          <Skeleton className="h-24" />
        </div>
      </div>
    )
  }

  if (infoError || !info) {
    return (
      <div className="container mx-auto py-6 space-y-6">
        <Button variant="ghost" asChild>
          <Link to="/python">
            <ArrowLeft className="h-4 w-4 mr-2" aria-hidden="true" />
            Back to Python strategies
          </Link>
        </Button>
        <Alert variant="destructive">
          <AlertTriangle className="h-4 w-4" aria-hidden="true" />
          <AlertTitle>Could not open strategy backtest</AlertTitle>
          <AlertDescription>{infoError || 'Strategy details were not available.'}</AlertDescription>
        </Alert>
      </div>
    )
  }

  return (
    <div className="container mx-auto py-6 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <Button variant="ghost" asChild>
          <Link to="/python">
            <ArrowLeft className="h-4 w-4 mr-2" aria-hidden="true" />
            Back to Python strategies
          </Link>
        </Button>
        {strategyId && (
          <Button variant="outline" size="sm" asChild>
            <Link to={`/python/${strategyId}/edit`}>
              <FileCode className="h-4 w-4 mr-2" aria-hidden="true" />
              Edit strategy code
            </Link>
          </Button>
        )}
      </div>

      <div className="space-y-1">
        <h1 className="text-2xl font-semibold tracking-tight">{info.strategy_name}</h1>
        <p className="text-sm text-muted-foreground">
          Historical bar replay with OpenAlgo risk rules, brokerage, statutory charges and lookahead
          verification. No orders are sent.
        </p>
      </div>

      {/* Configured strategy summary */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle className="text-lg">Configured strategy rules</CardTitle>
          <CardDescription>
            Read from the saved strategy file. Edit the file to change instrument, timeframe or risk
            parameters.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-4 text-sm">
            <div>
              <span className="block text-xs text-muted-foreground">Instrument</span>
              <span className="font-medium">
                {info.symbol || '--'} ({info.exchange})
              </span>
            </div>
            <div>
              <span className="block text-xs text-muted-foreground">Timeframe</span>
              <span className="font-medium">{info.interval}</span>
            </div>
            <div>
              <span className="block text-xs text-muted-foreground">Product / sides</span>
              <span className="font-medium">
                {info.product} / {info.sides}
              </span>
            </div>
            <div>
              <span className="block text-xs text-muted-foreground">Size</span>
              <span className="font-medium tabular-nums">
                {info.lots !== null
                  ? `${info.lots} lot(s)`
                  : `${formatIndian(info.quantity, 0)} qty`}
              </span>
            </div>
            <div>
              <span className="block text-xs text-muted-foreground">Stop loss</span>
              <span className="font-medium tabular-nums">
                {formatRuleValue(info.stop_loss_pct, info.stop_loss_points)}
              </span>
            </div>
            <div>
              <span className="block text-xs text-muted-foreground">Target</span>
              <span className="font-medium tabular-nums">
                {formatRuleValue(info.target_pct, info.target_points)}
              </span>
            </div>
            <div>
              <span className="block text-xs text-muted-foreground">Trailing stop</span>
              <span className="font-medium tabular-nums">
                {formatRuleValue(info.trail_pct, info.trail_points)}
              </span>
            </div>
            <div>
              <span className="block text-xs text-muted-foreground">Window (IST)</span>
              <span className="font-medium tabular-nums">
                {info.entry_start || 'Open'} - {info.square_off || info.entry_end || 'Close'}
              </span>
            </div>
          </div>
        </CardContent>
      </Card>

      {!info.can_backtest ? (
        <Alert variant="warning">
          <AlertTriangle className="h-4 w-4" aria-hidden="true" />
          <AlertTitle>This strategy cannot be replayed automatically</AlertTitle>
          <AlertDescription>{info.reason}</AlertDescription>
        </Alert>
      ) : (
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-lg">Run parameters</CardTitle>
            <CardDescription>
              Choose the historical window and candle source to replay through signals(df).
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={handleRunBacktest} className="space-y-4">
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5 items-end">
                <div className="space-y-2">
                  <Label htmlFor="bt-preset">Lookback range</Label>
                  <Select
                    value={preset}
                    onValueChange={(val) => handlePresetChange(val as RangePreset)}
                  >
                    <SelectTrigger id="bt-preset">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="30">Last 30 days</SelectItem>
                      <SelectItem value="60">Last 60 days</SelectItem>
                      <SelectItem value="90">Last 90 days</SelectItem>
                      <SelectItem value="180">Last 180 days</SelectItem>
                      <SelectItem value="custom">Custom dates</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-2">
                  <Label htmlFor="bt-start">Start date</Label>
                  <Input
                    id="bt-start"
                    type="date"
                    value={startDate}
                    onChange={(e) => {
                      setPreset('custom')
                      setStartDate(e.target.value)
                    }}
                    required
                  />
                </div>

                <div className="space-y-2">
                  <Label htmlFor="bt-end">End date</Label>
                  <Input
                    id="bt-end"
                    type="date"
                    value={endDate}
                    onChange={(e) => {
                      setPreset('custom')
                      setEndDate(e.target.value)
                    }}
                    required
                  />
                </div>

                <div className="space-y-2">
                  <Label htmlFor="bt-source">Candle source</Label>
                  <Select
                    value={source}
                    onValueChange={(val) => setSource(val as BacktestDataSource)}
                  >
                    <SelectTrigger id="bt-source">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="api">Connected broker</SelectItem>
                      <SelectItem value="db">Historify database</SelectItem>
                    </SelectContent>
                  </Select>
                </div>

                <div className="space-y-2">
                  <Label htmlFor="bt-capital">Starting capital (₹)</Label>
                  <Input
                    id="bt-capital"
                    type="number"
                    min={1000}
                    step={1000}
                    className="tabular-nums"
                    value={capitalInput}
                    onChange={(e) => setCapitalInput(e.target.value)}
                    required
                  />
                </div>
              </div>

              <div className="flex items-center justify-end gap-3 pt-2">
                <Button type="submit" disabled={running}>
                  <Play className="h-4 w-4 mr-2" aria-hidden="true" />
                  {running ? 'Running backtest...' : 'Run backtest'}
                </Button>
              </div>
            </form>
          </CardContent>
        </Card>
      )}

      {runError && (
        <Alert variant="destructive">
          <AlertTriangle className="h-4 w-4" aria-hidden="true" />
          <AlertTitle>Backtest could not complete</AlertTitle>
          <AlertDescription>{runError}</AlertDescription>
        </Alert>
      )}

      {result && (
        <div className="space-y-6">
          {result.lookahead_warning && (
            <Alert variant="warning">
              <AlertTriangle className="h-4 w-4" aria-hidden="true" />
              <AlertTitle>Future-bar lookahead detected</AlertTitle>
              <AlertDescription>{result.lookahead_warning}</AlertDescription>
            </Alert>
          )}

          {/* KPI strip */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-6">
            <KpiTile
              label="Net P&L"
              value={signedRupees(result.net_pnl)}
              sub={`${signedPercent(result.return_pct)} on ₹${formatIndian(result.capital, 0)}`}
              valueClassName={pnlToneClass(result.net_pnl)}
            />
            <KpiTile
              label="Trades & win rate"
              value={
                result.total_trades > 0 ? `${formatIndian(result.win_rate_pct, 2)}%` : '0 trades'
              }
              sub={`${formatIndian(result.winning_trades, 0)} won / ${formatIndian(result.total_trades, 0)} total`}
            />
            <KpiTile
              label="Profit factor"
              value={result.profit_factor === null ? '--' : formatIndian(result.profit_factor, 2)}
              title={result.profit_factor === null ? 'No losing trades in this period' : undefined}
              sub={`Avg ${signedRupees(result.avg_win)} / ${signedRupees(result.avg_loss)}`}
            />
            <KpiTile
              label="Max drawdown"
              value={`${formatIndian(result.max_drawdown_pct, 2)}%`}
              sub={`Largest loss ${signedRupees(result.largest_loss)}`}
              valueClassName={result.max_drawdown_pct < 0 ? 'text-loss' : 'text-foreground'}
            />
            <KpiTile
              label="Charges paid"
              value={`₹${money(result.total_charges)}`}
              sub={`Gross P&L ${signedRupees(result.gross_pnl)}`}
            />
            <KpiTile
              label="Buy and hold"
              value={signedPercent(result.buy_and_hold_pct)}
              sub={`${formatIndian(result.bars_count, 0)} bars (${formatDate(result.start_date)} - ${formatDate(result.end_date)})`}
              valueClassName={pnlToneClass(result.buy_and_hold_pct)}
            />
          </div>

          {/* Equity & Drawdown Chart */}
          <Card>
            <CardHeader className="pb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-lg">Performance curve</CardTitle>
                  <CardDescription>
                    Ending equity ₹{money(result.end_equity)} • Time in market{' '}
                    {formatIndian(result.exposure_pct, 1)}% of bars
                  </CardDescription>
                </div>
                {Object.keys(result.exit_reasons).length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {Object.entries(result.exit_reasons).map(([reason, count]) => (
                      <Badge key={reason} variant="secondary" className="tabular-nums">
                        {reason}: {formatIndian(count, 0)}
                      </Badge>
                    ))}
                  </div>
                )}
              </div>
            </CardHeader>
            <CardContent>
              <Tabs defaultValue="equity">
                <TabsList>
                  <TabsTrigger value="equity">Equity curve</TabsTrigger>
                  <TabsTrigger value="drawdown">Drawdown</TabsTrigger>
                </TabsList>
                <TabsContent value="equity" className="pt-4">
                  <EquityCurveChart
                    points={result.equity_curve}
                    kind="equity"
                    netPositive={result.net_pnl >= 0}
                  />
                </TabsContent>
                <TabsContent value="drawdown" className="pt-4">
                  <EquityCurveChart
                    points={result.equity_curve}
                    kind="drawdown"
                    netPositive={false}
                  />
                </TabsContent>
              </Tabs>
            </CardContent>
          </Card>

          {/* Trade log */}
          <Card>
            <CardHeader className="pb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <CardTitle className="text-lg">Simulated trades</CardTitle>
                  <CardDescription>
                    {result.total_trades === 0
                      ? 'No entry signals triggered during this date range.'
                      : `${formatIndian(result.total_trades, 0)} trades executed with slippage and charges included.`}
                  </CardDescription>
                </div>
                {result.trades.length > 0 && (
                  <Button variant="outline" size="sm" onClick={handleDownloadCsv}>
                    <Download className="h-4 w-4 mr-2" aria-hidden="true" />
                    Download trades CSV
                  </Button>
                )}
              </div>
            </CardHeader>
            <CardContent>
              {result.trades.length === 0 ? (
                <div className="py-8 text-center text-sm text-muted-foreground">
                  No trades occurred between {formatDate(result.start_date)} and{' '}
                  {formatDate(result.end_date)}. Try widening the lookback range.
                </div>
              ) : (
                <div className="max-h-[460px] overflow-auto rounded-md border">
                  <Table>
                    <TableHeader className="sticky top-0 z-10 bg-muted">
                      <TableRow>
                        <TableHead>Side</TableHead>
                        <TableHead>Entry time (IST)</TableHead>
                        <TableHead>Exit time (IST)</TableHead>
                        <TableHead className="text-right">Qty</TableHead>
                        <TableHead className="text-right">Entry (₹)</TableHead>
                        <TableHead className="text-right">Exit (₹)</TableHead>
                        <TableHead className="text-right">Charges (₹)</TableHead>
                        <TableHead className="text-right">Net P&L (₹)</TableHead>
                        <TableHead>Exit reason</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {result.trades.map((trade, index) => (
                        <TableRow key={`${trade.entry_time}-${trade.side}-${index}`}>
                          <TableCell>
                            <Badge variant="outline">{trade.side}</Badge>
                          </TableCell>
                          <TableCell className="tabular-nums whitespace-nowrap">
                            {formatDateTimeIst(new Date(trade.entry_time))}
                          </TableCell>
                          <TableCell className="tabular-nums whitespace-nowrap">
                            {formatDateTimeIst(new Date(trade.exit_time))}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">
                            {formatIndian(trade.quantity, 0)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">
                            {money(trade.entry)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums">
                            {money(trade.exit)}
                          </TableCell>
                          <TableCell className="text-right tabular-nums text-muted-foreground">
                            {money(trade.charges)}
                          </TableCell>
                          <TableCell
                            className={cn(
                              'text-right font-medium tabular-nums',
                              pnlToneClass(trade.net_pnl)
                            )}
                          >
                            {trade.net_pnl > 0
                              ? `+${money(trade.net_pnl)}`
                              : trade.net_pnl < 0
                                ? `-${money(trade.net_pnl)}`
                                : money(0)}
                          </TableCell>
                          <TableCell className="text-muted-foreground">{trade.reason}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  )
}
