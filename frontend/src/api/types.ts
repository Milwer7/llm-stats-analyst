export type ColumnKind = 'numeric' | 'categorical' | 'binary' | 'datetime'

export interface ColumnProfile {
  name: string
  dtype: string
  kind: ColumnKind
  n_missing: number
  n_unique: number
  levels?: string[]
}

export interface DatasetProfile {
  n_rows: number
  n_columns: number
  columns: ColumnProfile[]
}

export interface Dataset {
  id: string
  name: string
  profile: DatasetProfile
  preview: Record<string, unknown>[]
}

export interface AnalysisStep {
  tool: string
  arguments: Record<string, unknown>
  output: Record<string, unknown>
  is_error: boolean
}

export interface AnalysisResult {
  answer: string
  steps: AnalysisStep[]
  provider: string
  model: string
  input_tokens: number
  output_tokens: number
  duration_seconds: number
  completed: boolean
}

export interface Health {
  status: string
  provider: string
  model: string
}

export type PowerDesign = 'two_means' | 'two_proportions' | 'anova'
export type PowerSolveFor = 'sample_size' | 'power' | 'mde'

export interface PowerRequest {
  design: PowerDesign
  solve_for: PowerSolveFor
  alpha: number
  power?: number
  alternative: 'two-sided' | 'one-sided'
  n_per_group?: number
  ratio?: number
  effect_size?: number
  mean_difference?: number
  std_dev?: number
  baseline_rate?: number
  absolute_lift?: number
  relative_lift?: number
  k_groups?: number
}

export interface PowerResult {
  design: PowerDesign
  solve_for: PowerSolveFor
  method: string
  alpha: number
  power: number
  alternative: string
  effect_size: Record<string, number | null>
  sample_size: Record<string, number>
  assumptions: string[]
  warnings: string[]
}
