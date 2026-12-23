// Client for the `ds-msp studio` JSON API (ds_msp/studio/server.py). Types cover the fields
// the viewer reads; the documents carry more.

export type Level = "PASS" | "WARN" | "FAIL" | string;

export interface RunSummary {
  id: string;
  root: number;
  path: string;
  name: string;
  run_id?: string | null;
  created_utc?: string | null;
  n_cameras?: number | null;
  n_frames?: number | null;
  models?: string[];
  fit_level?: Level | null;
  median_px?: number | null;
  p95_px?: number | null;
  solver_status?: string | null;
  n_weak?: number | null;
  lens_failed?: string[] | null;
  accuracy_status?: string | null;
  error?: string;
}

export interface ErrorStats {
  n: number;
  mean: number;
  median: number;
  p95: number;
  max: number;
  rms: number;
  inlier_frac?: number;
  n_gross?: number;
}

export interface Intrinsics {
  cam_id: number;
  model: string;
  width: number;
  height: number;
  params: { name: string; value: number; sigma: number | null }[];
}

export interface Extrinsics {
  cam_id: number;
  is_ref: boolean;
  T_c_ref: number[][];
  center_in_ref: number[];
  baseline: number;
  rot_deg: number;
}

export interface LensCam {
  frames: number;
  sigma_median_px: number | null;
  sigma_p95_px?: number | null;
  sigma_median_widened_px: number | null;
  t_factor: number | null;
  params_at_bound: string[];
  ok: boolean;
  reasons: string[];
}

export interface CrossvalCam {
  frames_halves: number[];
  applicable: boolean;
  error_estimate_px?: number | null;
  ok?: boolean;
}

export interface AuditFinding {
  kind: string;
  cam: number | null;
  cams?: number[] | null;
  params?: string[];
  ratio?: number;
  message?: string;
  hint?: string;
}

export interface PairSigma {
  rotation_sigma_deg: number | null;
  centre_sigma: number | null;
  /** The same, widened for the number of frames (Student-t), as the uncertainty gate uses. */
  rotation_sigma_deg_t?: number | null;
  centre_sigma_t?: number | null;
}

export interface Report {
  /** The user's name for each camera, by camera number, when the run had names. */
  camera_names?: Record<string, string> | null;
  /** Unit of the square size (m, cm or mm) when the config named it. */
  length_unit?: string;
  fit?: { level: Level; message: string; basis?: string };
  capture?: { n_cameras: number; ref_cam_id: number; n_objects: number; n_frames: number;
    n_observations: number; n_corners: number };
  models?: Record<string, string>;
  per_camera_errors_px?: Record<string, ErrorStats>;
  overall_errors_px?: ErrorStats;
  intrinsics?: Intrinsics[];
  extrinsics?: Extrinsics[];
  audit?: { n_weak: number; n_soft: number; findings: AuditFinding[];
    coverage?: Record<string, { tilt_range_deg?: number; periphery_frac?: number }> } | null;
}

export interface Acceptance {
  accuracy_status?: string;
  /** Whether physical accuracy was measured: EVALUATED, or NOT_EVALUATED without reference poses. */
  accuracy_evaluation_status?: string | null;
  limit_checks?: { status?: string; all_pass?: boolean | null } | null;
  profile?: string;
  min_camera_coverage?: number;
  coverage?: Record<string, { coverage: number; n_observed: number }> | null;
  rejected_observations?: Record<string, unknown>[];
  /** Views ("cam:frame" or "cam:frame:board") left out of this calibration on request. */
  excluded_views?: string[];
  config_warnings?: string[];
  solver?: { final_stage?: string; final_status?: string;
    stages?: { stage: string; status: string; iterations: number; rms: number }[] } | null;
  extrinsic_uncertainty?: { units?: Record<string, string>; pairs?: Record<string, PairSigma>;
    within_limits?: boolean | null;
    limits?: { max_rotation_sigma_deg?: number | null; max_centre_sigma?: number | null } } | null;
  observability?: { n_weak: number; findings: AuditFinding[] } | null;
  lens_gate?: string;
  lens?: { limit_px: number; failed: string[]; cameras: Record<string, LensCam> } | null;
  crossval_gate?: string;
  crossval?: { applicable: boolean; reason?: string; limit_px?: number; failed?: string[];
    cameras?: Record<string, CrossvalCam> } | null;
  diagnostics?: { outliers?: Record<string, { outlier_frac: number | null }>;
    board_flatness?: Record<string, Record<string, { n_corners: number; sag_ptp: number | null; rms: number | null }>>;
    files?: Record<string, string> } | null;
}

export type VerdictLevel = "accept" | "check" | "improve" | "reject";

export interface VerdictAction {
  level: VerdictLevel;
  text: string;
  cams: string[];
  evidence: "lens" | "frames" | "residuals" | "rig" | "links" | "tech" | null;
  check: string;
}

export interface Verdict {
  level: VerdictLevel;
  headline: string;
  cameras: Record<string, { level: VerdictLevel; reasons: string[] }>;
  rig_reasons: { level: VerdictLevel; reason: string; check: string }[];
  actions: VerdictAction[];
  n_actions: number;
  max_shown: number;
  outlier_check_frac: number;
}

export interface CameraDiagnostics {
  cam: number;
  width: number | null;
  height: number | null;
  band_px: number | null;
  outliers: { n_observed: number; n_valid: number; n_within: number; outlier_frac: number | null } | null;
  residuals: { n_total: number; n_valid: number; n_shown: number; u: number[]; v: number[];
    dx: number[]; dy: number[]; within: boolean[]; rms_px: number | null } | null;
  worst_frames: { frame: number; n: number; rms_px: number; max_px: number; n_outside: number }[] | null;
  n_frames?: number;
  lens: { nx: number; ny: number; u: number[]; v: number[]; sigma_px: (number | null)[];
    unbounded: boolean; observed: boolean[]; limit_px: number | null;
    zones?: { answer: string; zones: ("trusted" | "extrapolated" | "uncertain" | "none")[];
      share: { trusted: number; extrapolated: number; uncertain: number }; limit_px: number;
      sigma_median_px: number | null; sigma_max_trusted_px: number | null } | null } | null;
  pattern?: { kind: "none" | "edges" | "regional"; answer: string; rms_px: number; typical_px: number;
    edge_growth: number | null;
    rings: { from: number; to: number; n: number; median_px: number | null; p90_px: number | null }[];
    grid: { nx: number; ny: number; cells: { i: number; j: number; n: number; mx: number | null; my: number | null; biased: boolean }[] };
  } | null;
}

export interface PrecisionRow {
  pair: string; rotation: number | null; centre: number | null; rotation_ratio: number | null;
  centre_ratio: number | null; determined: boolean; over: boolean; worst_ratio: number | null;
}

export interface PrecisionDoc {
  ok: boolean; reason?: string; frames?: number; from_run?: boolean;
  limits?: { rotation: number | null; centre: number | null };
  n_pairs?: number; n_over?: number; n_undetermined?: number; rows?: PrecisionRow[];
  worst_rotation?: PrecisionRow | null; worst_centre?: PrecisionRow | null;
  /** Photos of the same kind needed in total; null when within the limits or not estimable. */
  frames_needed?: number | null; times?: number | null;
}

export interface RunDoc {
  schema: string;
  schema_version: number;
  id: string;
  name: string;
  summary: RunSummary;
  report: Report;
  acceptance: Acceptance | null;
  manifest: {
    run_id?: string;
    created_utc?: string;
    software?: Record<string, unknown>;
    configuration?: { resolved?: Record<string, unknown> };
  } | null;
  files: { name: string; bytes: number }[];
  verdict?: Verdict;
  has_diagnostics?: boolean;
  /** The folder holds the calib_param.yml it was calibrated with. */
  has_config?: boolean;
}

// -- a result on its own capture ---------------------------------------------------------------

export interface SceneDoc {
  boards: { id: number; points: number[][]; outline: number[][] }[];
  /** T maps target coordinates into the reference camera's frame. */
  frames: { frame: number; T: number[][] }[];
  /** How photos are matched to frames: recorded in the result, assumed from file numbers, or none. */
  photos: "recorded" | "assumed" | "none";
}

export interface FrameStat { frame: number; n: number; rms_px: number; max_px: number; n_outside: number; boards?: number[] }

export interface FrameCorners {
  cam: number; frame: number; n: number;
  u: number[]; v: number[]; dx: number[]; dy: number[]; within: boolean[];
  /** Index of each corner's board, and its number on that board. */
  board?: number[]; corner?: number[];
  photo: boolean;
}

export interface PairDoc {
  ok: boolean; reason?: string;
  distance: number; position: number[];
  yaw_deg: number; pitch_deg: number; roll_deg: number; angle_deg: number;
  rotation_sigma_deg: number | null; position_sigma: number | null;
  /** How far from the first camera the boards were, in scene units. */
  working_distance?: number | null;
}

export interface TaskDoc {
  ok: boolean; reason?: string;
  /** triangulate: both cameras locate the point. transfer: one camera's point handed to the other. */
  mode: "triangulate" | "transfer";
  distance: number; baseline: number; pixel_noise: number;
  depth: number; sideways: number;
  from_cameras: { depth: number; sideways: number };
  from_pixels: { depth: number; sideways: number };
  /** False when the run holds no lens uncertainty: any error in the lenses is not counted. */
  lens_recorded?: boolean;
  relation?: "each_other" | "apart" | "no_shared_view";
  axes_deg?: number;
  /** The second camera from above, in the first camera's frame: [x, z]. */
  plan?: { b: [number, number]; axis: [number, number] };
  curve?: { distance: number; depth: number; sideways: number }[];
}

// -- setting up and running a calibration -------------------------------------------------

export interface SchemaProp {
  type: string | string[];
  default: unknown;
  description: string;
  enum?: unknown[];
  minimum?: number;
  items?: { type: string };
  "x-group": string;
  "x-level": "basic" | "expert";
}

export interface ConfigSchema {
  properties: Record<string, SchemaProp>;
  "x-groups": { id: string; title: string }[];
  /** Per profile, the defaults it uses in place of each property's own default. */
  "x-profiles"?: Record<string, Values>;
}

export type Values = Record<string, unknown>;
export interface Problem { key: string; message: string }

export interface BrowseDoc {
  ref: string | null;
  path: string | null;
  name: string;
  parent: string | null;
  images: number;
  dirs: { name: string; ref: string; path: string; images: number; result: boolean; locked?: boolean }[];
  files: { name: string; path: string }[];
  /** True when this Studio can open any folder on the computer. */
  anywhere?: boolean;
  places?: { name: string; ref: string; path: string }[];
}

/** One camera of an earlier result, offered as a starting lens. */
export interface SavedLens {
  camera: number; model: string | null; size: [number, number] | null; fx: number | null;
  kind: "saved" | "file"; path: string; index: number; status: string | null; median_px?: number | null;
  /** The user's name for this camera in that result, when it has one. */
  name?: string | null;
}
export interface LensCatalogRun {
  id: string; name: string; path: string; created_utc: string | null; median_px: number | null;
  fit_level: string | null; cameras: SavedLens[];
}
/** Where one camera's starting lens comes from (ADR-0038). */
export interface LensSource {
  camera: number; kind: "estimate" | "saved" | "file"; path?: string; index?: number;
  /** Page only: how it was chosen (an earlier result can also be read as a file). */
  via?: "result" | "file";
  /** Keep this camera's lens exactly as given while the others are worked out. */
  hold?: boolean;
}

export interface ScanDoc {
  cam_prefix: string | null;
  number_camera: number;
  cameras: { index: number; folder: string; images: number; width: number | null;
    height: number | null; frames: number }[];
  shared_frames: number;
  problems: string[];
  /** Every subfolder, and whether it is proposed as a camera. */
  folders: { name: string; images: number; proposed: boolean; reason: string;
    width: number | null; height: number | null }[];
  /** A folder with photos would not be used: the user must say which folder is which camera. */
  needs_lineup: boolean;
  notes: string[];
  /** For a folder of links: the folder and subfolders it stands for. */
  lineup: { root: string; cameras: { camera: string; folder: string }[] } | null;
  /** Files in the same folder that a calibration can use. */
  found?: { name: string; path: string; kind: "settings" | "lens" | "corners" }[];
  /** Photos kept directly in the folder itself (one camera's photos, without a subfolder). */
  direct_images?: number;
}

export interface BoardCheck {
  cameras: { index: number; folder: string; tried: number; found: number;
    corners_max: number; corners_of: number;
    /** Boards found in any checked photo of this camera, and how many the settings describe. */
    boards_seen?: number[]; boards_of?: number;
    /** The tried photo that showed the most corners, and where they were found in it. */
    sample: { photo: number; file: string; width: number; height: number; corners: [number, number][]; boards?: number[] } | null;
    /** A photo that was checked (the sample's when there is one): the one to show. */
    shown?: number | null }[];
  found: number;
  tried: number;
  message: string;
  /** Why no board was found, when the photos tell: another marker dictionary, other marker
   * numbers, the other layout or a smaller board. */
  hint?: string;
}

/** The board size Studio read from the markers in a few photos. */
export interface BoardGuess {
  ok: boolean; number_x_square: number | null; number_y_square: number | null;
  /** How many different boards appeared in the photos that were read. */
  boards_seen: number; markers: number; photos: number; message: string;
  /** Marker width over square width as measured in the photos; null when they do not settle it. */
  marker_fill?: number | null;
  /** How many pairs of touching markers the measurement rests on. */
  marker_fill_pairs?: number;
  /** The marker dictionary the photos show, when it is not the one set. */
  charuco_dictionary?: string;
}

export interface ConfigCheck {
  ok: boolean;
  problems: Problem[];
  warnings: string[];
  yaml: string;
  values: Values;
}

export type JobState = "queued" | "running" | "done" | "failed" | "cancelled" | "interrupted";

export interface JobBrief {
  id: string;
  name: string;
  state: JobState;
  created_utc: string;
  started_utc: string | null;
  finished_utc: string | null;
  exit_code: number | null;
  error: string | null;
  has_result: boolean;
  queue_position: number | null;
  /** The earlier result whose corner detections this calibration reuses. */
  reused_from?: string | null;
  /** A rig calibration, or an export of LDC meshes and Isaac LUTs. */
  kind?: "rig" | "export";
}

export interface JobProgress {
  phase: "starting" | "detecting" | "solving" | "saving" | "done";
  stage: string | null;
  stage_index: number;
  stages: { name: string; t: number }[];
  detect: Record<string, [number, number]> | null;
  save: Record<string, [number, number]> | null;
  iter: { it: number; max_iter: number; rms: number | null; cost: number | null } | null;
  elapsed: number | null;
  history: [number, number][];
  scene?: { cameras: number; observations: number };
  final_rms?: number | null;
}

export interface RepeatCompare { ok: boolean; reason?: string; same?: boolean; rows?: { what: string; same: boolean }[] }

export interface JobDoc extends JobBrief {
  progress: JobProgress;
  command: string;
  log: string[];
  /** Set on a job that repeats a result: its id, and once done whether it reproduced it. */
  repeat_of?: string | null;
  repeat?: RepeatCompare;
  /** An export job's exports.json, once written. */
  exports?: ExportSummary | null;
  /** A finished calibration's median and 95th-percentile reprojection error, as its result
   *  page shows them; null when the report does not hold them. */
  errors_px?: { median?: number; p95?: number } | null;
}

export interface LdcRow {
  camera: string; record?: string; mesh?: string; problem?: string;
  output_size?: [number, number]; q3_overflow?: boolean; n_invalid_nodes?: number;
  /** Mesh cells where the camera model is not one-to-one: the image repeats or scrambles there. */
  folded_cells?: number;
  /** False when no LDC output block size keeps each block's input within the board's memory. */
  board_fits?: boolean; out_block?: [number | null, number | null];
  median_px?: number | null; p99_px?: number | null; max_px?: number | null;
  in_view_fraction?: number | null; notes?: string[];
}
export interface LutRow {
  camera: string; manifest?: string; problem?: string; texture_size?: [number, number]; round_trip_max_px?: number;
}
/** exports.json: what a rig run or an export wrote for each camera. */
export interface ExportSummary {
  ldc: { folder: string; cameras: LdcRow[]; settings?: { output_size: number[]; downsample_factor: number; balance: number } } | null;
  isaac_lut: { folder: string; cameras: LutRow[]; settings?: { texture_size: number[] } } | null;
}
export type ExportSource =
  | { kind: "file"; path: string }
  | { kind: "result"; id: string }
  | { kind: "typed"; cameras: Record<string, unknown>[] };
export interface ExportSpec {
  source: ExportSource; cameras: string[];
  ldc: { output_size: number[]; downsample_factor: number; balance: number } | null;
  lut: { texture_size: number[] } | null;
}
export interface LensViewImage { src: string; width: number; height: number }
export interface LensViewDoc {
  camera: string; kind: "ldc" | "lut"; from_files: boolean; used_photo: boolean;
  frames: number[]; frame: number | null;
  /** With the overlay on: the share of the corrected picture misplaced by more than 0.5 px and 2 px. */
  overlay?: { over_half_px: number; over_2_px: number } | null;
  images: { camera?: LensViewImage; corrected?: LensViewImage; render?: LensViewImage };
}
export interface LensViewOpts { camera: string; kind: "ldc" | "lut"; photo: boolean; frame: number | null; overlay: boolean; width: number }
export interface SourceCamera { camera: string; model: string | null; width: number | null; height: number | null; problem: string | null }
export interface ExportCheckRow {
  camera: string; model: string; width: number; height: number;
  ldc?: { output_size: [number, number]; mesh_size: [number, number]; q3_overflow: boolean; n_invalid_nodes: number;
    median_px: number | null; p99_px: number | null; max_px: number | null; in_view_fraction: number | null };
}

export interface KeypointsScan {
  path: string;
  number_camera: number;
  number_board: number;
  cameras: { index: number; width: number; height: number; frames: number; sightings: number; boards: number[] }[];
  pixel_convention: string | null;
  reused_target: string | null;
  problems: string[];
}

export interface IntrinsicsScan {
  path: string;
  cameras: { index: number; model: string | null; fx: number; fy: number; cx: number; cy: number;
    width: number | null; height: number | null }[];
}

export interface LensAdvice {
  cam: number; views: number; chosen: string;
  verdict: "ok" | "misfit" | "caution" | "unknown"; message: string; suggested: string | null;
  fov_h_deg: number | null; measured_to_deg: number | null;
  reference_px: number | null; chosen_px: number | null; standard_px?: number | null;
  /** The type Studio sets when asked to choose; null: leave it as it is. */
  pick?: string | null;
}

export interface LensHealth {
  cam: number; verdict: "ok" | "misfit" | "unknown"; message: string;
  given_px: number | null; reference_px: number | null; views: number;
}

/** How far a result's corners lie from where its calibration expects them. */
export interface ErrorSpread {
  n: number; median_px?: number; max_px?: number;
  /** above[k] = corners further than grid_px[k] pixels. */
  grid_px: number[]; above: number[];
  dx: number[]; dy: number[];
}

export interface CaptureHistory {
  root_path: string;
  runs: { id: string; name: string; created_utc: string | null; n_cameras: number | null;
    models: string[]; median_px: number | null; has_config: boolean;
    reuse?: { ok: boolean; why: string } }[];
  /** The newest earlier result whose corner detections fit the current settings. */
  reusable: string | null;
}

export interface Fingerprint {
  ok: boolean; reason?: string;
  run_id?: string; created_utc?: string; configuration_sha256?: string;
  config_path?: string; overrides?: string[];
  n_inputs?: number; input_bytes?: number;
  observations?: { n_corners?: number; n_observations?: number; sha256?: string } | null;
  software?: { version?: string | null; commit?: string | null; dirty?: boolean | null };
  python?: string | null;
  can_repeat?: boolean;
}

export interface InputCheck {
  ok: boolean; checked: number; same: boolean;
  n_missing: number; n_changed: number; n_appeared: number;
  missing: string[]; changed: string[]; appeared: string[];
}

/** An error from the API; `problems` names the settings at fault when the server listed them. */
/** An earlier result of the same photos with the same settings and release (ledger). */
export interface AlreadyCalibrated {
  folder: string;
  decision: string;
  exit_code: number;
  created_utc: string;
  /** Its Studio id, or null when it is outside the folders Studio was started with. */
  id: string | null;
}

export class ApiError extends Error {
  problems: Problem[];
  already: AlreadyCalibrated | null;
  constructor(message: string, problems: Problem[] = [], already: AlreadyCalibrated | null = null) {
    super(message);
    this.problems = problems;
    this.already = already;
  }
}


// -- live capture (ADR-0039) ------------------------------------------------------------
export interface LiveMode { fourcc: string; width: number; height: number; fps: number | null; stride?: number | null }
export interface PixelOrder { order: string | null; how: string; confidence: number | null; reported?: string; pending?: boolean }
export interface LiveProbe { ok: boolean; frames: number; fps: number | null; mode: LiveMode | null;
  order: PixelOrder | null; error: string | null; suspect?: { ratio: number | null; suspect: boolean } | null }
export interface LiveDevice {
  id: string; kind: "v4l2" | "replay" | "index"; name: string; path: string | null; modes: LiveMode[];
  current: LiveMode | null; capture: boolean | null; busy: number[]; in_session?: boolean;
  profile: { pixel_order: string | null; color: boolean | null; note: string | null } | null;
  probe?: LiveProbe | null; images?: number; by_path?: string | null;
  /** A camera by number: the OpenCV backend it was found with. */
  backend?: string | null;
}
/** A saved live session: where it is, its photos and the camera it was taken with. */
export interface LiveSaved {
  name: string; folder: string; save_in: string; frames: number; updated_utc: string | null;
  image_size: number[] | null; model: string | null; camera_label: string | null;
  device: string | null; by_path: string | null; mode: LiveMode | null; sessions: number;
}
export interface LiveExisting { folder: string; save_in: string; exists: boolean; session: LiveSaved | null; problem: string | null }
export interface LiveCapability {
  available: boolean; v4l2: boolean; replay: { id: string; name: string; images: number }[];
  /** Cameras by number through OpenCV (every platform), found on request. */
  index?: boolean; scanned?: boolean; folders?: boolean;
  /** The server's platform, and whether V4L2 devices can be listed there (Linux only). */
  platform?: string; v4l2_platform?: boolean;
  profiles: { file: string; count: number; error: string | null } | null;
  default_save_in?: string;
  sessions: LiveSaved[];
  current?: { id: string; name: string; state: string; running: boolean } | null;
}
export interface LiveCheck { id: string; label: string; ok: boolean; value: string | null }
export interface LiveGuidance {
  grid: { rows: number; cols: number; counts: number[][]; visible: boolean[][] | null; covered_frac: number; min_corners: number };
  angle: { occupancy: number[]; periphery_frac: number; reference_deg: number | null; max_deg: number | null } | null;
  poses: { views: number; nearer: Record<string, number>; tilt_max_deg: number | null;
    distance_min: number | null; distance_max: number | null; distance_ratio: number | null };
  audit: { n_weak: number; n_soft: number; findings: { kind: string; params: string[]; message: string }[];
    periphery_frac: number | null; tilt_range_deg: number | null } | null;
  next: { text: string; target: { kind: string; region?: string; nearer?: string } };
  ready: boolean; checks: LiveCheck[];
}
export interface LiveErrorStats { n: number; median_px: number | null; p95_px: number | null; max_px: number | null }
export interface LiveHeldOut { frames: number; corners: number; median_px: number | null; p95_px: number | null }
/** The provisional lens's reprojection error on the newest frame and on frames that were not
 * saved (held out from its fit): over the last few seconds and per fit version. */
export interface LiveError {
  fit: number | null; fit_views: number | null; rough?: boolean; gain: number; ok_px: number; bad_px: number; min_fit_views: number;
  this_frame: (LiveErrorStats & {
    frame: number; fit: number; centre: LiveErrorStats | null; edge: LiveErrorStats | null;
    reference_deg: number | null; repeat: boolean; held_out: boolean; in_sample: boolean;
    pose: { distance_m: number; tilt_deg: number; nearer: string | null };
  }) | null;
  held_out: LiveHeldOut & { window_s: number };
  history: { fit: number; rough?: boolean; views: number; saved_views: number; fit_median_px: number | null;
    samples: number; corners: number; held_out_median_px: number | null; held_out_p95_px: number | null }[];
}
export interface LiveStatus {
  id: string; name: string; state: string; error: string | null; size: [number, number] | null;
  folder: string; save_in: string; sessions: number;
  camera: { label: string | null; device: string | null; by_path: string | null };
  source: Record<string, unknown>; detector: string; model: string; auto: boolean; min_capture: number;
  stats: { frames: number; analysed: number; dropped: number; fps: number | null; mean_fps: number;
    latency_ms: number | null; analysis_ms: number | null; pose_ms?: number | null; preview_seq: number };
  pixel_check: { ratio: number | null; suspect: boolean } | null;
  pixel_order: PixelOrder | null;
  current: { corners: number; sharpness: number | null; speed_px_s: number | null; steady: boolean;
    sharp: boolean | null; adds: string[]; useful?: boolean; duplicate_of: string | null; why_not: string | null } | null;
  frames: { name: string; corners: number; auto: boolean; sharpness: number | null; reasons?: string[];
    geometry: { tilt_deg: number; nearer: string | null; distance: number } | null }[];
  lens: { source?: string | null; fit?: number; model: string; median_px: number; views: number; fitted_on: number; params: Record<string, number> } | null;
  fitting: boolean; guidance: LiveGuidance | null; live_error?: LiveError | null;
  background?: { running: { run: number; views: number; seconds: number } | null;
    last: { run: number; views: number; model: string; median_px: number | null; p95_px: number | null;
      mean_px: number | null; finished_utc: string; seconds: number } | null;
    error: string | null; every: number; min_views: number };
  keep_rule?: { max_frames: number; min_corners: number; cooldown_s: number;
    progress: { completed: number; total: number; checks: { label: string; complete: boolean }[]; unmeasurable_tilt: number } };
}

/** A lens fingerprint: what a lensinfo export holds (ds_msp.studio.lensprint.summary). */
export interface LensPrint {
  key: string; bytes: number;
  /** The lens the file presents: the converted one, for a file a conversion wrote. */
  model: string; param_names: string[]; params: number[];
  /** The calibration every conversion starts from. */
  source_model: string; source_params: number[];
  converted: { fit_rms_px: number; max_fov_deg: number | null; fit_reach_deg: number } | null;
  width: number; height: number; n_views: number; n_corners: number; board: [number, number];
  noise_px: number | null; reach_deg: number;
}
/** One camera's export in a result folder. */
export interface LensPrintRow extends Partial<LensPrint> {
  camera: string; dsl: string; png: string | null; problem?: string;
}
export interface LensTarget { name: string; params: string[]; perspective: boolean }
/** One field of view the converter tried for a pinhole target (``null``: everything it can image). */
export interface FovRow { max_fov_deg: number | null; fit_rms_px: number; p95_px: number; n_corners: number; fit_reach_deg: number }
export interface ConvertReport {
  fit_rms_px: number; median_px: number; p95_px: number;
  n_views: number; n_corners: number; n_corners_total: number; n_left_out: number; n_beyond_90deg: number;
  reach_deg: number; fit_reach_deg: number; max_fov_deg: number | null;
  fov_mode: "all" | "auto" | "given"; fov_tol_px: number; perspective: boolean;
  fov_sweep?: FovRow[]; converged: boolean; warning: string | null; seconds: number;
  /** Fitted parameters that end at a bound of the model's valid range. */
  at_bounds?: { param: string; value: number; bound: number; side: "lower" | "upper"; lower: number; upper: number }[];
  nfev?: number; max_nfev?: number; hit_max_nfev?: boolean;
  /** One plain sentence per parameter at a bound and for a fit stopped on its evaluation cap. */
  notes?: string[];
}
export interface Converted {
  model: string; source_model: string; params: number[]; param_names: string[];
  width: number; height: number; result: string; command: string[]; report: ConvertReport;
  /** The converted lens as a lensinfo (the original calibration plus the converted lens). */
  lens: LensPrint;
}

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    let problems: Problem[] = [];
    let already: AlreadyCalibrated | null = null;
    try {
      const body = await res.json();
      detail = body.detail ?? detail;
      problems = body.problems ?? [];
      already = body.already ?? null;
    } catch {
      /* not JSON */
    }
    throw new ApiError(typeof detail === "string" ? detail : `${res.status}`, problems, already);
  }
  return (await res.json()) as T;
}

async function getJSON<T>(path: string): Promise<T> {
  return parse<T>(await fetch(path, { credentials: "same-origin" }));
}

// The header marks the request as sent by this page: the server refuses changes without it.
async function postJSON<T>(path: string, body: unknown): Promise<T> {
  return parse<T>(await fetch(path, {
    method: "POST",
    credentials: "same-origin",
    headers: { "content-type": "application/json", "x-dsmsp-studio": "1" },
    body: JSON.stringify(body),
  }));
}

export type BoardPreview = {
  svg: string; layout: [number, number, number, number]; fields: Values | null;
  ids?: [number, number][];
  /** The YAML to save, or null when the measured print cannot be calibrated with. */
  settings: string | null; rig?: string;
  /** The two lines printed above the pattern. */
  label: [string, string];
  /** A measured print compared with the design, when one was given. */
  check: { scale_across: number; scale_down: number; size_mm: number; usable: boolean; message: string } | null;
};

export const api = {
  boardPreview: (values: Values) => postJSON<BoardPreview>("api/boards/generate", values),
  boardPDF: (values: Values) => postJSON<{pdf:string}>("api/boards/generate", {...values,pdf:true}),
  liveCapability: () => getJSON<LiveCapability>("api/live/capability"),
  liveDevices: () => getJSON<LiveDevice[]>("api/live/devices"),
  liveProbe: (device: string) => postJSON<LiveProbe>("api/live/probe", { device }),
  /** Open cameras 0..5 briefly to find which numbers deliver frames. */
  liveScan: () => postJSON<LiveDevice[]>("api/live/scan", {}),
  liveStart: (body: Record<string, unknown>) => postJSON<LiveStatus>("api/live/start", body),
  liveStatus: (id: string) => getJSON<LiveStatus>(`api/live/status?id=${encodeURIComponent(id)}`),
  livePreviewUrl: (id: string, seq: number) => `api/live/preview?id=${encodeURIComponent(id)}&seq=${seq}`,
  /** The preview as an MJPEG stream: an <img> pointed at it updates by itself. */
  liveStreamUrl: (id: string, fps = 20) => `api/live/stream?id=${encodeURIComponent(id)}&fps=${fps}`,
  liveFrameUrl: (id: string, name: string, w = 240) =>
    `api/live/frame?id=${encodeURIComponent(id)}&name=${encodeURIComponent(name)}&w=${w}`,
  liveCapture: (id: string) => postJSON<{ saved: { name: string }; status: LiveStatus }>("api/live/capture", { id }),
  liveDelete: (id: string, name: string) => postJSON<LiveStatus>("api/live/delete", { id, name }),
  liveAuto: (id: string, auto: boolean) => postJSON<LiveStatus>("api/live/auto", { id, auto }),
  liveRecheck: (id: string) => postJSON<LiveStatus>("api/live/recheck", { id }),
  liveStop: (id: string) => postJSON<LiveStatus>("api/live/stop", { id }),
  liveExisting: (name: string, saveIn: string | null) =>
    getJSON<LiveExisting>(`api/live/existing?name=${encodeURIComponent(name)}${saveIn ? `&save_in=${encodeURIComponent(saveIn)}` : ""}`),
  /** ``frames``: the saved views the page shows; only those are calibrated. */
  liveCalibrate: (id: string, name: string, model: string, saveIn: string | null, frames: string[]) =>
    postJSON<JobDoc>("api/live/calibrate", { id, name, model, save_in: saveIn, frames }),
  health: () =>
    getJSON<{ ok: boolean; version: string; api_version: number; can_run?: boolean }>("api/health"),
  schema: () => getJSON<ConfigSchema>("api/schema/rig-config"),
  browse: (ref: string | null) =>
    getJSON<BrowseDoc>(ref == null ? "api/browse" : `api/browse?ref=${encodeURIComponent(ref)}`),
  /** Serve one more folder: its results are listed and new results can be saved in it. */
  addRoot: (path: string) => postJSON<{ index: number; path: string }>("api/roots/add", { path }),
  scanPhotos: (root_path: string, cam_prefix?: string, frame_pattern?: string) =>
    postJSON<ScanDoc>("api/photos/scan", { root_path, cam_prefix, frame_pattern }),
  stageLineup: (root_path: string, folders: string[]) =>
    postJSON<{ root_path: string }>("api/photos/lineup", { root_path, folders }),
  /** Turn lens values typed on the page into a lens file. */
  lensValues: (cameras: Record<string, unknown>[]) => postJSON<IntrinsicsScan>("api/lens/values", { cameras }),
  folderThumbUrl: (root: string, folder: string) =>
    `api/photos/folder-thumb?path=${encodeURIComponent(root)}&folder=${encodeURIComponent(folder)}`,
  checkBoard: (values: Values) => postJSON<BoardCheck>("api/photos/check-board", { values }),
  findBoard: (values: Values) => postJSON<BoardGuess>("api/photos/find-board", { values }),
  /** A scaled-down photo of one camera in a photo folder that has no result yet. */
  thumbUrl: (root: string, cam: number, photo = 0, prefix?: string | null) =>
    `api/photos/thumb?path=${encodeURIComponent(root)}&cam=${cam}&photo=${photo}${prefix ? `&prefix=${encodeURIComponent(prefix)}` : ""}`,
  checkConfig: (values: Values) => postJSON<ConfigCheck>("api/config/check", { values }),
  importConfig: (text: string) =>
    postJSON<{ values: Values; unknown: string[]; problems: Problem[] }>("api/config/import", { text }),
  configOf: (id: string) =>
    getJSON<{ values: Values; unknown: string[]; problems: Problem[]; name: string; changed?: boolean }>(
      `api/config?id=${encodeURIComponent(id)}`),
  sourceConfig: (path: string) =>
    getJSON<{ values: Values; unknown: string[]; problems: Problem[]; path: string;
      repointed?: { key: string; was: string; now: string }[]; missing?: { key: string; was: string }[] }>(
      `api/source/config?path=${encodeURIComponent(path)}`),
  runErrors: (id: string) => getJSON<ErrorSpread>(`api/run/errors?id=${encodeURIComponent(id)}`),
  sourceKeypoints: (path: string) => getJSON<KeypointsScan>(`api/source/keypoints?path=${encodeURIComponent(path)}`),
  sourceIntrinsics: (path: string) => getJSON<IntrinsicsScan>(`api/source/intrinsics?path=${encodeURIComponent(path)}`),
  fingerprint: (id: string) => getJSON<Fingerprint>(`api/run/fingerprint?id=${encodeURIComponent(id)}`),
  fingerprintCheck: (id: string) => getJSON<InputCheck>(`api/run/fingerprint/check?id=${encodeURIComponent(id)}`),
  repeatJob: (id: string, root: number, name: string) => postJSON<JobDoc>("api/jobs/repeat", { id, root, name }),
  jobs: () => getJSON<JobBrief[]>("api/jobs"),
  job: (id: string) => getJSON<JobDoc>(`api/job?id=${encodeURIComponent(id)}`),
  /** Rejects with an ApiError whose `already` is set when these photos were already
   * calibrated with these settings; `again` calibrates anyway. */
  startJob: (root: number, name: string, values: Values, reuse?: string | null, again = false) =>
    postJSON<JobDoc>("api/jobs", { root, name, values, reuse: reuse ?? undefined, again: again || undefined }),
  lensAdvice: (values: Values, cam: number, choose = false) => postJSON<LensAdvice>("api/photos/lens-advice", { values, cam, choose }),
  lensHealth: (values: Values, cam: number) => postJSON<LensHealth>("api/photos/lens-health", { values, cam }),
  captureHistory: (values: Values) => postJSON<CaptureHistory>("api/capture/history", { values }),
  cancelJob: (id: string) => postJSON<{ id: string; state: JobState }>("api/job/cancel", { id }),
  runs: () => getJSON<RunSummary[]>("api/runs"),
  run: (id: string) => getJSON<RunDoc>(`api/run?id=${encodeURIComponent(id)}`),
  diagnostics: (id: string, cam: string) =>
    getJSON<CameraDiagnostics>(`api/run/diagnostics?id=${encodeURIComponent(id)}&cam=${encodeURIComponent(cam)}`),
  scene: (id: string) => getJSON<SceneDoc>(`api/run/scene?id=${encodeURIComponent(id)}`),
  frames: (id: string, cam: string) =>
    getJSON<{ cam: number; frames: FrameStat[] }>(`api/run/frames?id=${encodeURIComponent(id)}&cam=${cam}`),
  frame: (id: string, cam: string, frame: number) =>
    getJSON<FrameCorners>(`api/run/frame?id=${encodeURIComponent(id)}&cam=${cam}&frame=${frame}`),
  photoUrl: (id: string, cam: string | number, frame: number, w = 1280) =>
    `api/run/photo?id=${encodeURIComponent(id)}&cam=${cam}&frame=${frame}&w=${w}`,
  undistortedUrl: (id: string, cam: string | number, frame: number, balance = 0.5) =>
    `api/run/undistorted?id=${encodeURIComponent(id)}&cam=${cam}&frame=${frame}&balance=${balance}`,
  /** Every earlier result's cameras, as starting lenses for a new calibration. */
  lensCatalog: () => getJSON<{ results: LensCatalogRun[] }>("api/lens/catalog"),
  pair: (id: string, a: string | number, b: string | number) =>
    getJSON<PairDoc>(`api/run/pair?id=${encodeURIComponent(id)}&a=${a}&b=${b}`),
  precision: (id: string, rotation: number | null, centre: number | null) =>
    getJSON<PrecisionDoc>(`api/run/precision?id=${encodeURIComponent(id)}${rotation != null ? `&rotation=${rotation}` : ""}${centre != null ? `&centre=${centre}` : ""}`),
  task: (id: string, a: string | number, b: string | number, distance: number, pixelNoise: number) =>
    getJSON<TaskDoc>(`api/run/task?id=${encodeURIComponent(id)}&a=${a}&b=${b}&distance=${distance}&pixel_noise=${pixelNoise}`),
  exportCameras: (source: ExportSource) =>
    postJSON<{ format: string | null; file: string | null; cameras: SourceCamera[] }>("api/export/cameras", { source }),
  exportCheck: (spec: ExportSpec) => postJSON<{ cameras: ExportCheckRow[] }>("api/export/check", { spec }),
  startExport: (root: number, name: string, spec: ExportSpec) => postJSON<JobDoc>("api/jobs/export", { root, name, spec }),
  exportView: (spec: ExportSpec, o: LensViewOpts) => postJSON<LensViewDoc>("api/export/view", { spec, ...o }),
  runExportView: (id: string, o: LensViewOpts) =>
    getJSON<LensViewDoc>(`api/run/export-view?id=${encodeURIComponent(id)}&camera=${encodeURIComponent(o.camera)}&kind=${o.kind}&photo=${o.photo}&overlay=${o.overlay}&width=${o.width}${o.frame != null ? `&frame=${o.frame}` : ""}`),
  runExports: (id: string) => getJSON<{ exports: ExportSummary | null }>(`api/run/exports?id=${encodeURIComponent(id)}`),
  exportFileUrl: (id: string, path: string) =>
    `api/run/export-file?id=${encodeURIComponent(id)}&path=${encodeURIComponent(path)}`,
  fileUrl: (id: string, name: string) =>
    `api/run/file?id=${encodeURIComponent(id)}&name=${encodeURIComponent(name)}`,
  lensTargets: () => getJSON<{ targets: LensTarget[]; convert: boolean }>("api/lensinfo/targets"),
  runLensPrints: (id: string) => getJSON<{ cameras: LensPrintRow[] }>(`api/run/lensinfo?id=${encodeURIComponent(id)}`),
  runLensFileUrl: (id: string, path: string) =>
    `api/run/lensinfo-file?id=${encodeURIComponent(id)}&path=${encodeURIComponent(path)}`,
  lensPictureUrl: (key: string, qr = false, download = false) =>
    `api/lensinfo/picture?key=${key}${qr ? "&qr=1" : ""}${download ? "&download=1" : ""}`,
  lensFileUrl: (key: string) => `api/lensinfo/file?key=${key}`,
  /** Open a .dsl, lens.png or screenshot: the file itself is the request body. */
  openLens: async (file: Blob) => parse<LensPrint>(await fetch("api/lensinfo/open", {
    method: "POST", credentials: "same-origin",
    headers: { "content-type": "application/octet-stream", "x-dsmsp-studio": "1" }, body: file,
  })),
  convertLens: (key: string, target: string, maxFov?: number | null) =>
    postJSON<Converted>("api/lensinfo/convert", { key, target, max_fov_deg: maxFov ?? null }),
  convertedUrl: (result: string, format: "json" | "yaml") => `api/lensinfo/converted?result=${result}&format=${format}`,
};
