import { useState } from 'react'
import { api } from '../api/client'
import type { PowerDesign, PowerRequest, PowerResult, PowerSolveFor } from '../api/types'

const DESIGNS: Record<PowerDesign, string> = {
  two_proportions: 'Two proportions (conversion A/B test)',
  two_means: 'Two means (t-test)',
  anova: '3+ group means (one-way ANOVA)',
}

const SOLVE_FOR: Record<PowerSolveFor, string> = {
  sample_size: 'Sample size',
  power: 'Power',
  mde: 'Minimum detectable effect',
}

type Fields = Record<string, string>

const DEFAULTS: Fields = {
  alpha: '0.05',
  power: '0.8',
  alternative: 'two-sided',
  n_per_group: '1000',
  ratio: '1',
  baseline_pct: '10',
  lift_kind: 'relative',
  lift_pct: '10',
  effect_kind: 'raw',
  mean_difference: '2',
  std_dev: '10',
  cohens_d: '0.2',
  k_groups: '3',
  cohens_f: '0.25',
}

export function PowerCalculator() {
  const [design, setDesign] = useState<PowerDesign>('two_proportions')
  const [solveFor, setSolveFor] = useState<PowerSolveFor>('sample_size')
  const [fields, setFields] = useState<Fields>(DEFAULTS)
  const [result, setResult] = useState<PowerResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const set = (name: string) => (event: { target: { value: string } }) =>
    setFields((current) => ({ ...current, [name]: event.target.value }))
  const num = (name: string) => Number(fields[name])
  const needsEffect = solveFor !== 'mde'

  function buildRequest(): PowerRequest {
    const payload: PowerRequest = {
      design,
      solve_for: solveFor,
      alpha: num('alpha'),
      alternative: design === 'anova' ? 'two-sided' : (fields.alternative as PowerRequest['alternative']),
    }
    if (solveFor !== 'power') payload.power = num('power')
    if (solveFor !== 'sample_size') payload.n_per_group = Math.round(num('n_per_group'))
    if (design !== 'anova') payload.ratio = num('ratio')

    if (design === 'two_proportions') {
      payload.baseline_rate = num('baseline_pct') / 100
      if (needsEffect && fields.lift_kind === 'relative') payload.relative_lift = num('lift_pct') / 100
      if (needsEffect && fields.lift_kind === 'absolute') payload.absolute_lift = num('lift_pct') / 100
    } else if (design === 'two_means') {
      if (fields.effect_kind === 'raw') {
        payload.std_dev = num('std_dev')
        if (needsEffect) payload.mean_difference = num('mean_difference')
      } else if (needsEffect) {
        payload.effect_size = num('cohens_d')
      }
    } else {
      payload.k_groups = Math.round(num('k_groups'))
      if (needsEffect) payload.effect_size = num('cohens_f')
    }
    return payload
  }

  async function calculate() {
    setBusy(true)
    setError(null)
    try {
      setResult(await api.power(buildRequest()))
    } catch (err) {
      setResult(null)
      setError((err as Error).message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="card">
      <header className="card-header">
        <h2>Plan an experiment</h2>
        <span className="muted">Deterministic calculator, no dataset or LLM needed</span>
      </header>

      <form
        className="power-form"
        onSubmit={(event) => {
          event.preventDefault()
          void calculate()
        }}
      >
        <label>
          Design
          <select value={design} onChange={(event) => setDesign(event.target.value as PowerDesign)}>
            {Object.entries(DESIGNS).map(([value, label]) => (
              <option key={value} value={value}>{label}</option>
            ))}
          </select>
        </label>
        <label>
          Solve for
          <select value={solveFor} onChange={(event) => setSolveFor(event.target.value as PowerSolveFor)}>
            {Object.entries(SOLVE_FOR).map(([value, label]) => (
              <option key={value} value={value}>{label}</option>
            ))}
          </select>
        </label>

        <NumberField label="Significance level (α)" value={fields.alpha} onChange={set('alpha')} step="0.01" />
        {solveFor !== 'power' && (
          <NumberField label="Power (1 − β)" value={fields.power} onChange={set('power')} step="0.05" />
        )}
        {solveFor !== 'sample_size' && (
          <NumberField
            label={design === 'anova' ? 'Observations per group' : 'Observations in group 1 (control)'}
            value={fields.n_per_group}
            onChange={set('n_per_group')}
            step="1"
          />
        )}
        {design !== 'anova' && (
          <>
            <label>
              Alternative
              <select value={fields.alternative} onChange={set('alternative')}>
                <option value="two-sided">Two-sided</option>
                <option value="one-sided">One-sided (direction fixed in advance)</option>
              </select>
            </label>
            <NumberField label="Allocation ratio (n₂ / n₁)" value={fields.ratio} onChange={set('ratio')} step="0.1" />
          </>
        )}

        {design === 'two_proportions' && (
          <>
            <NumberField label="Baseline rate (%)" value={fields.baseline_pct} onChange={set('baseline_pct')} step="0.1" />
            {needsEffect && (
              <>
                <label>
                  Lift to detect
                  <select value={fields.lift_kind} onChange={set('lift_kind')}>
                    <option value="relative">Relative (% of baseline)</option>
                    <option value="absolute">Absolute (percentage points)</option>
                  </select>
                </label>
                <NumberField label="Lift" value={fields.lift_pct} onChange={set('lift_pct')} step="0.1" />
              </>
            )}
          </>
        )}

        {design === 'two_means' && (
          <>
            <label>
              Effect expressed as
              <select value={fields.effect_kind} onChange={set('effect_kind')}>
                <option value="raw">Raw difference and SD</option>
                <option value="d">Cohen's d</option>
              </select>
            </label>
            {fields.effect_kind === 'raw' ? (
              <>
                {needsEffect && (
                  <NumberField label="Mean difference" value={fields.mean_difference} onChange={set('mean_difference')} step="any" />
                )}
                <NumberField label="Standard deviation" value={fields.std_dev} onChange={set('std_dev')} step="any" />
              </>
            ) : (
              needsEffect && <NumberField label="Cohen's d" value={fields.cohens_d} onChange={set('cohens_d')} step="0.05" />
            )}
          </>
        )}

        {design === 'anova' && (
          <>
            <NumberField label="Number of groups" value={fields.k_groups} onChange={set('k_groups')} step="1" />
            {needsEffect && (
              <NumberField label="Cohen's f" value={fields.cohens_f} onChange={set('cohens_f')} step="0.05" />
            )}
          </>
        )}

        <button type="submit" disabled={busy}>{busy ? 'Calculating…' : 'Calculate'}</button>
      </form>

      {error && <p className="error-banner">{error}</p>}
      {result && <PowerResultView result={result} />}
    </section>
  )
}

function NumberField(props: {
  label: string
  value: string
  step: string
  onChange: (event: { target: { value: string } }) => void
}) {
  return (
    <label>
      {props.label}
      <input type="number" inputMode="decimal" value={props.value} step={props.step} onChange={props.onChange} />
    </label>
  )
}

function PowerResultView({ result }: { result: PowerResult }) {
  const sizes = result.sample_size
  const twoGroups = result.design !== 'anova'
  return (
    <div className="power-result">
      <div className="tiles">
        {twoGroups ? (
          <>
            <Tile label="Group 1" value={fmtInt(sizes.group_1)} />
            <Tile label="Group 2" value={fmtInt(sizes.group_2)} />
          </>
        ) : (
          <Tile label={`Per group (×${sizes.k_groups})`} value={fmtInt(sizes.per_group)} />
        )}
        <Tile label="Total" value={fmtInt(sizes.total)} />
        <Tile label={result.solve_for === 'power' ? 'Power' : 'Achieved power'} value={fmtPct(sizes.achieved_power)} />
      </div>

      <table>
        <tbody>
          {Object.entries(result.effect_size).map(([name, value]) => (
            <tr key={name}>
              <th>{name.replaceAll('_', ' ')}</th>
              <td>{formatEffect(name, value)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      {result.warnings.map((warning) => (
        <p key={warning} className="warning">{warning}</p>
      ))}
      <details>
        <summary className="muted">Method and assumptions</summary>
        <p className="muted">{result.method}, α = {result.alpha}, {result.alternative}.</p>
        <ul className="muted">
          {result.assumptions.map((assumption) => (
            <li key={assumption}>{assumption}</li>
          ))}
        </ul>
      </details>
    </div>
  )
}

function Tile({ label, value }: { label: string; value: string }) {
  return (
    <div className="tile">
      <small>{label}</small>
      <strong>{value}</strong>
    </div>
  )
}

const RATE_FIELDS = new Set(['baseline_rate', 'target_rate', 'relative_lift'])

function formatEffect(name: string, value: number | null): string {
  if (value === null) return '—'
  if (name === 'absolute_lift') return `${(value * 100).toFixed(2)} pp`
  if (RATE_FIELDS.has(name)) return fmtPct(value, 2)
  return value.toLocaleString(undefined, { maximumFractionDigits: 4 })
}

function fmtInt(value: number | undefined): string {
  return value === undefined ? '—' : value.toLocaleString()
}

function fmtPct(value: number | undefined, digits = 1): string {
  return value === undefined ? '—' : `${(value * 100).toFixed(digits)}%`
}
