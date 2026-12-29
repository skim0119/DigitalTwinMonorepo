import type { Graph, Timing, TreeGraph } from "./visualization/search"
export type Goal = [winding: number, positionMm: number, angleDeg: number]
export type Limits = { peak: number; preload: number; count: number }
export type PlannerInfo = {
  algorithms: Record<string, string>
  waypoint_limits: Limits
  point: boolean
  point_protocol: string
  tip_tracking: boolean
  physical_optimize: boolean
  profiles: boolean
  cameras: string[]
  recording_options: boolean
  workspace?: string
  defaultWorkspace?: string
  last_edit?: string
  recordings: Recording[]
  trash?: Recording[]
}
export type Recording = {
  id: string
  side: string
  wall_ms: number
  commands?: number
  managed?: boolean
  status: string
  tracking?: boolean
  bytes?: Record<string, number>
}
export type Pose = {
  motor: number[]
  xyz: number[][]
  final: boolean
  held?: boolean
  matched?: boolean
  measured?: number[]
  ideal?: number[][]
  rms?: number
}
export type Geometry = { xyz: number[][]; turn: number; fit: number; overlap: number; outside: number }

export type RecentPlan = { id: string; time: number; goal: number[]; speed: number; algorithm: string }
export interface Scene {
  revision: string
  live: boolean
  custom?: boolean
  moved?: boolean
  geom: { center_mm: number[]; axis: number[]; markers_mm?: Record<string, number[]> }
  cylinder: string
  radius: number
  length: number
  side?: number
  tip?: number
  assumed: boolean
  goals: Goal[]
  rounds: number
  speed: number
  cameras: { name: string; roi_px?: number[] }[]
  tracked: string[]
  clips: boolean
  radii: number[]
  lengths: number[]
  missing: string[]
  markers?: number[][]
  rest?: number[][]
  recent?: RecentPlan[]
  fits: Record<string, string>
}
export type ProfileTiming = { ticks: number[]; release: number }
export type Profile = {
  ticks: number[]
  values: number[][]
  locked: number[]
  release: number
  floor: number
  peak: number
  slew: number
  measured?: number[][]
}

export interface Trial {
  // Knot and phase indices are in 60 Hz controller ticks. Display frames are 20 Hz.
  start: number
  hold: number
  release: number
  stop: number
  speed?: number
  prepare_ticks?: number
  profile?: Profile
  planning?: { search?: { waypoints?: Pose[] } }
  profile_edited?: boolean
  nominal?: Trial["prediction"]
  trajectory_session?: string
  repetition?: number
  approach?: string
  needs_edit?: string
  path_kgf?: number[][]
  measured?: number[][]
  planned?: number[][]
  frames?: number[][][]
  terminal_mm?: number[][]
  waypoint_node?: number
  rrt_graph?: TreeGraph
  waypoint_errors_mm?: number[]
  return_errors_mm?: number[]
  return_times_s?: number[]
  trackingFrames?: number[][][]
  showTip?: (index: number) => void
  playUntil?: number
  comparison?: { fixed: Replay; mpc: Replay; interval_ticks: number }
  path_note?: string
  path_ok?: boolean
  goal: Goal
  verified?: boolean | string
  targets_changed?: boolean
  prediction: {
    turn?: number
    gap_max_mm?: number
    marker_spacing_mm?: number
    first_contact_height_mm?: number
    contact_station_mm?: number
    first_tangent_deg?: number
    first_contact_lateral_mm?: number
    guard_mm?: Record<string, number>
    clearance_error?: string
    admissible?: boolean
    rest?: { ready: boolean }
    min_turn_deg: number
    winding: number
    angle_deg?: number
    axial_mm?: number
    side?: string
    min_links: number
    success?: boolean
    wrapped?: boolean
    via_tip?: boolean
    friction_check?: Record<string, string[]>
  }
}

interface Replay {
  frames: number[][][]
  prediction: Trial["prediction"]
  rms_mm: number
  feasible: boolean
  decisions: { solve_ms: number; no_feasible_forecast: boolean }[]
}
export interface PlanResult {
  blocked?: number
  recent?: RecentPlan[]
  duration?: number
  peak?: number
  waypoints?: Pose[]
  graph?: Graph
  timing?: Timing
  recording?: { status: string; closest_sample?: number }
  trials: Trial[]
  plan_id?: string
  session?: string
  algorithm?: string
  speed: number
  elapsed_s?: number
  profile?: Profile
  pathway?: boolean
  draft?: string
  distances?: number[][]
}
export interface Selection {
  scene: Scene
  data: Pick<PlanResult, "plan_id" | "speed" | "distances" | "waypoints"> & { trials: Record<number, Trial> }
  index: number
  speed: string
  goal: Goal
  time: number
}
