//! Single-map viewer. Left-drag to pan, scroll wheel to zoom (centred on cursor).

mod gpu;
mod route;
mod tile_cache;
mod view;

use bytemuck::cast_slice;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use wgpu::util::DeviceExt;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, Touch, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use crate::gpu::{Renderer, RouteVertex, TileInstance, ViewUniform};
use crate::route::{Route, MAX_ROUTES};
use crate::tile_cache::TileCache;
use crate::view::ViewTransform;

/// Per-route colour pairs `(active, inactive)`. Indexed by slot. Active is
/// the full-saturation colour used when the route is currently being edited;
/// inactive is a paler version so the other routes recede visually.
const ROUTE_COLORS: [([f32; 3], [f32; 3]); MAX_ROUTES] = [
    ([0.95, 0.10, 0.10], [1.00, 0.70, 0.70]), // 1 — red
    ([0.10, 0.30, 0.85], [0.65, 0.75, 0.95]), // 2 — blue
    ([0.10, 0.55, 0.20], [0.60, 0.85, 0.60]), // 3 — green
];

// Cache budget for decoded tiles. Each tile is 64*64*4 = 16 KB on the GPU,
// so 8192 tiles ≈ 128 MB. Must comfortably exceed (2*MAX_HALF+1)² so the
// progressive-fill frontier doesn't evict tiles it just loaded.
const TILE_CACHE_SIZE: usize = 8192;

// Where the current route auto-saves to (GPX 1.1). Loaded once at startup,
// rewritten after every add/undo/clear.
const ROUTE_FILE: &str = r"C:\maps\current-route.gpx";

// Where the elevation profile PNG goes when the user presses P.
const PROFILE_FILE: &str = r"C:\maps\current-route-profile.png";

// OS Terrain 50 root directory. Optional; if missing the P key prints a
// warning and the profile feature stays disabled.
const DEM_DIR: &str = r"C:\maps\OS Terrain 50";

// Spacing between elevation samples along the route in metres. 25 m gives a
// smooth profile on the 50 m DEM grid without overwhelming the chart.
const PROFILE_STEP_M: f64 = 25.0;

/// Events injected into the winit loop from outside the windowing system.
/// Currently only GPS fixes, delivered from the `sensor` UDP thread via an
/// `EventLoopProxy`.
enum UserEvent {
    Gps(sensor::Fix),
}

struct App {
    qct_path: std::path::PathBuf,
    initial_at: Option<(f64, f64)>,
    catalog: Option<catalog::Catalog>,
    state: Option<AppState>,
    // A fix that arrived before the window/state existed; applied once
    // `resumed` has built the `AppState`.
    pending_fix: Option<sensor::Fix>,
}

struct AppState {
    window: Arc<Window>,
    renderer: Renderer,
    qct: Arc<qct::Qct>,
    current_path: std::path::PathBuf,
    catalog: Option<catalog::Catalog>,
    cache: TileCache,
    view: ViewTransform,
    cursor: Option<(f64, f64)>,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    last_status_at: Instant,
    // Active touch finger id -> per-finger metadata. Drives one-finger pan,
    // two-finger pinch (≥3 fingers ignored), double-tap zoom-in, two-finger-tap
    // zoom-out, and one-finger inertia. While non-empty, mouse drag is
    // suppressed so OS-synthesised mouse events don't double-pan.
    touches: HashMap<u64, TouchInfo>,
    pinch_prev: Option<PinchState>,
    // Highest concurrent finger count during the current gesture (since the
    // touch set was last empty). Used to recognise two-finger taps.
    peak_touch_count: usize,
    // Last completed single-finger tap, for double-tap detection.
    last_tap: Option<(Instant, (f64, f64))>,
    // Recent one-finger move samples (≤TOUCH_VELOCITY_WINDOW old). Drives the
    // velocity computed when the finger lifts.
    pan_samples: Vec<(Instant, (f64, f64))>,
    // Current inertial pan velocity in screen pixels per second, if active.
    pan_velocity: Option<(f64, f64)>,
    last_inertia_tick: Option<Instant>,
    // Anchor (midpoint + finger separation) captured when the touch count
    // becomes 2, so the horizontal-swipe detector can measure net motion
    // from the gesture's start rather than frame to frame.
    two_finger_start: Option<PinchState>,
    // Set true once a two-finger swipe has fired its detail switch this
    // gesture; reset when the count leaves 2 so each fresh pair can fire.
    two_finger_swipe_fired: bool,
    // Route drawing — accumulating waypoints in lat/lon so the route follows
    // real geography across detail-level swaps.
    // Up to MAX_ROUTES independent routes; only one is "active" at a time and
    // receives edits. The others stay visible on the map (paler colour) so the
    // user can compare them. P writes a comparison PNG covering all non-empty
    // slots in their respective colours.
    routes: [Route; MAX_ROUTES],
    active_route: usize,
    route_mode: bool,
    // For mouse click detection (down + up at the same spot within a short
    // window — distinct from drag-pan).
    mouse_press_at: Option<(Instant, (f64, f64))>,
    // OS Terrain 50 elevation lookup. None if the DEM directory was missing
    // at startup; the P key then logs a warning instead of crashing.
    dem: Option<Arc<dem::Dem>>,
    // In-window elevation-profile overlay. Some(bind_group) means "show the
    // chart centred on top of the map this frame". Esc or another P press
    // clears it.
    profile_overlay: Option<Arc<wgpu::BindGroup>>,
    // GPS follow: when true, each incoming fix recentres the view on the user's
    // position. Toggled with `G` so the user can pan freely without the map
    // snapping back. Starts on so the first fix takes the view straight there.
    follow: bool,
    // Most recent fix received, kept so toggling follow back on can re-centre
    // immediately without waiting for the next datagram.
    last_fix: Option<sensor::Fix>,
    // True once we've warned that a fix is off every catalogued sheet; reset on
    // the next on-sheet fix so the warning prints once per off-grid stretch.
    off_grid_warned: bool,
    // Throttle for the per-fix status print (fixes can arrive several times a
    // second; one log line per second is plenty).
    last_gps_log: Instant,
}

#[derive(Clone, Copy)]
struct TouchInfo {
    start_pos: (f64, f64),
    last_pos: (f64, f64),
    started_at: Instant,
}

#[derive(Clone, Copy)]
struct PinchState {
    midpoint: (f64, f64),
    distance: f64,
}

// Tap and inertia tuning.
const TAP_MAX_DURATION: std::time::Duration = std::time::Duration::from_millis(250);
const TAP_MAX_TRAVEL_PX: f64 = 18.0;
const DOUBLE_TAP_INTERVAL: std::time::Duration = std::time::Duration::from_millis(320);
const DOUBLE_TAP_RADIUS_PX: f64 = 40.0;
const TAP_ZOOM_FACTOR: f64 = 2.0;
// Use only the most recent ~120 ms of motion for the inertial launch velocity.
const TOUCH_VELOCITY_WINDOW: std::time::Duration = std::time::Duration::from_millis(120);
// Inertia starts only when the finger was actually moving fast at lift-off.
const INERTIA_MIN_LAUNCH_PX_S: f64 = 250.0;
// Stop once the residual is slower than the user could perceive as motion.
const INERTIA_STOP_PX_S: f64 = 8.0;
// Per-second decay factor (velocity ← velocity * DECAY^dt_seconds). 0.15 ≈
// a 2-second glide for a typical flick before falling below the stop threshold.
const INERTIA_DECAY_PER_S: f64 = 0.15;
// Two-finger horizontal swipe must drag the midpoint this far horizontally
// (with little vertical motion and little pinch change) before it fires a
// detail-level switch. Fires once per two-finger gesture.
const TWO_FINGER_SWIPE_THRESHOLD_PX: f64 = 100.0;
// Distance between the two fingers may vary by this fraction without
// disqualifying the swipe — true pinches usually move ≥20% one way or the other.
const TWO_FINGER_SWIPE_PINCH_TOLERANCE: f64 = 0.18;

impl App {
    fn new(
        qct_path: std::path::PathBuf,
        initial_at: Option<(f64, f64)>,
        catalog: Option<catalog::Catalog>,
    ) -> Self {
        Self { qct_path, initial_at, catalog, state: None, pending_fix: None }
    }
}

impl ApplicationHandler<UserEvent> for App {
    /// A GPS fix arrived from the UDP listener. Stash it and, if following,
    /// recentre. If the window isn't up yet, hold it as `pending_fix`.
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        let UserEvent::Gps(fix) = event;
        match self.state.as_mut() {
            Some(s) => {
                s.last_fix = Some(fix);
                if s.last_gps_log.elapsed().as_millis() > 1000 {
                    println!(
                        "gps: ({:.5}, {:.5})  alt {}  sats {}",
                        fix.lat,
                        fix.lon,
                        fix.alt_m.map(|a| format!("{a:.0}m")).unwrap_or_else(|| "—".into()),
                        fix.sats.map(|n| n.to_string()).unwrap_or_else(|| "—".into()),
                    );
                    s.last_gps_log = Instant::now();
                }
                if s.follow {
                    center_on_fix(s, fix);
                }
            }
            None => self.pending_fix = Some(fix),
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let qct = Arc::new(qct::Qct::open(&self.qct_path).expect("open qct"));
        let (px_w, px_h) = qct.pixel_dimensions();
        println!(
            "loaded {}: {}x{} px, {}x{} tiles",
            qct.header.long_title, px_w, px_h, qct.header.tile_width, qct.header.tile_height
        );

        let window_attrs = Window::default_attributes()
            .with_title(format!("qct-view — {}", qct.header.long_title))
            .with_inner_size(PhysicalSize::new(1280, 800));
        let window = Arc::new(event_loop.create_window(window_attrs).expect("create window"));
        let renderer = pollster::block_on(Renderer::new(window.clone()));
        let size = window.inner_size();
        let viewport_w = size.width as f64;
        let viewport_h = size.height as f64;
        // For small maps, fit-to-window. For huge maps (where fit-to-window
        // would try to render hundreds of thousands of tiles), drop to native
        // 1:1 in the centre so the user can pan/zoom from a sane starting point.
        let total_tiles =
            qct.header.tile_width as u64 * qct.header.tile_height as u64;
        let initial_zoom = if total_tiles <= 4096 {
            let zoom_fit = (viewport_w / px_w as f64).min(viewport_h / px_h as f64);
            zoom_fit.max(1.0 / 16.0)
        } else {
            1.0
        };
        println!(
            "initial zoom = {initial_zoom:.4}  ({} total tiles, {})",
            total_tiles,
            if total_tiles <= 4096 { "fit-to-window" } else { "native 1:1, centred" }
        );
        let (cx, cy) = if let Some((lat, lon)) = self.initial_at {
            let (px, py) = qct.georef.latlon_to_pixel(qct::LatLon { lat, lon });
            let in_range = px >= 0.0 && py >= 0.0 && px <= px_w as f64 && py <= px_h as f64;
            if in_range {
                println!("centering on ({lat}, {lon}) -> pixel ({px:.1}, {py:.1})");
                (px, py)
            } else {
                eprintln!(
                    "WARN: lat/lon ({lat}, {lon}) maps to pixel ({px:.1}, {py:.1}) which is outside this map ({px_w}x{px_h}); falling back to map centre"
                );
                (px_w as f64 * 0.5, px_h as f64 * 0.5)
            }
        } else {
            (px_w as f64 * 0.5, px_h as f64 * 0.5)
        };
        let view = ViewTransform::new(cx, cy, initial_zoom, viewport_w, viewport_h);
        let cache = TileCache::new(
            qct.clone(),
            renderer.device.clone(),
            renderer.queue.clone(),
            renderer.tile_bind_group_layout.clone(),
            renderer.sampler.clone(),
            TILE_CACHE_SIZE,
        );

        self.state = Some(AppState {
            window,
            renderer,
            qct,
            current_path: self.qct_path.clone(),
            catalog: self.catalog.take(),
            cache,
            view,
            cursor: None,
            dragging: false,
            last_cursor: None,
            last_status_at: Instant::now(),
            touches: HashMap::new(),
            pinch_prev: None,
            peak_touch_count: 0,
            last_tap: None,
            pan_samples: Vec::new(),
            pan_velocity: None,
            last_inertia_tick: None,
            two_finger_start: None,
            two_finger_swipe_fired: false,
            routes: {
                let path = std::path::Path::new(ROUTE_FILE);
                match route::load_gpx(path) {
                    Ok(rs) => {
                        for (i, r) in rs.iter().enumerate() {
                            if !r.points.is_empty() {
                                println!(
                                    "loaded route {}: {} pt, {:.3} km from {}",
                                    i + 1,
                                    r.points.len(),
                                    r.total_metres() / 1000.0,
                                    ROUTE_FILE
                                );
                            }
                        }
                        rs
                    }
                    Err(e) => {
                        eprintln!("WARN: could not load {ROUTE_FILE}: {e}; starting fresh");
                        [Route::new(), Route::new(), Route::new()]
                    }
                }
            },
            active_route: 0,
            route_mode: false,
            mouse_press_at: None,
            dem: load_dem(),
            profile_overlay: None,
            follow: true,
            last_fix: None,
            off_grid_warned: false,
            last_gps_log: Instant::now(),
        });
        // A fix may have arrived during GPU/window init; apply it now so the
        // map opens already centred on the user (unless --at pinned the view).
        if let Some(fix) = self.pending_fix.take() {
            let s = self.state.as_mut().unwrap();
            s.last_fix = Some(fix);
            if s.follow && self.initial_at.is_none() {
                center_on_fix(s, fix);
            }
        }
        self.state.as_ref().unwrap().window.request_redraw();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = self.state.as_mut() else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput {
                event: KeyEvent { physical_key: PhysicalKey::Code(KeyCode::Escape), state: ElementState::Pressed, .. },
                ..
            } => {
                // Esc dismisses an active profile overlay first, then quits.
                if s.profile_overlay.is_some() {
                    s.profile_overlay = None;
                    s.window.request_redraw();
                } else {
                    event_loop.exit();
                }
            }
            WindowEvent::KeyboardInput {
                event: KeyEvent { physical_key: PhysicalKey::Code(code), state: ElementState::Pressed, .. },
                ..
            } => {
                // Keyboard zoom (+/-) about screen centre, pan with arrow keys.
                let centre = (s.view.viewport_w * 0.5, s.view.viewport_h * 0.5);
                let pan_step = 80.0;
                match code {
                    KeyCode::Equal | KeyCode::NumpadAdd => {
                        s.view.zoom_about((0.25_f64).exp(), centre.0, centre.1);
                        s.window.request_redraw();
                    }
                    KeyCode::Minus | KeyCode::NumpadSubtract => {
                        s.view.zoom_about((-0.25_f64).exp(), centre.0, centre.1);
                        s.window.request_redraw();
                    }
                    KeyCode::ArrowLeft => { s.view.pan_screen(pan_step, 0.0); s.window.request_redraw(); }
                    KeyCode::ArrowRight => { s.view.pan_screen(-pan_step, 0.0); s.window.request_redraw(); }
                    KeyCode::ArrowUp => { s.view.pan_screen(0.0, pan_step); s.window.request_redraw(); }
                    KeyCode::ArrowDown => { s.view.pan_screen(0.0, -pan_step); s.window.request_redraw(); }
                    KeyCode::BracketRight => switch_detail(s, 1),
                    KeyCode::BracketLeft => switch_detail(s, -1),
                    KeyCode::KeyR => {
                        s.route_mode = !s.route_mode;
                        let r = &s.routes[s.active_route];
                        println!(
                            "route mode {}  active=route {} ({} pt, {:.3} km)",
                            if s.route_mode { "ON" } else { "OFF" },
                            s.active_route + 1,
                            r.points.len(),
                            r.total_metres() / 1000.0
                        );
                    }
                    KeyCode::KeyU => {
                        let active = s.active_route;
                        if let Some(p) = s.routes[active].pop() {
                            let r = &s.routes[active];
                            println!(
                                "route {}: undid point ({:.5}, {:.5}); now {} pt, {:.3} km",
                                active + 1, p.lat, p.lon, r.points.len(), r.total_metres() / 1000.0
                            );
                            persist_routes(&s.routes);
                            s.window.request_redraw();
                        }
                    }
                    KeyCode::KeyC => {
                        let active = s.active_route;
                        if !s.routes[active].points.is_empty() {
                            let n = s.routes[active].points.len();
                            s.routes[active].clear();
                            println!("route {}: cleared {n} point(s)", active + 1);
                            persist_routes(&s.routes);
                            s.window.request_redraw();
                        }
                    }
                    KeyCode::KeyP => {
                        // Pressing P with the overlay already up dismisses it,
                        // making P a single-key toggle.
                        if s.profile_overlay.is_some() {
                            s.profile_overlay = None;
                            s.window.request_redraw();
                        } else {
                            write_route_profile(s);
                        }
                    }
                    KeyCode::KeyG => {
                        s.follow = !s.follow;
                        println!(
                            "gps follow {}{}",
                            if s.follow { "ON" } else { "OFF" },
                            if s.follow && s.last_fix.is_none() { " (waiting for first fix)" } else { "" }
                        );
                        if s.follow {
                            if let Some(fix) = s.last_fix {
                                center_on_fix(s, fix);
                            }
                        }
                    }
                    KeyCode::Digit1 | KeyCode::Numpad1 => set_active_route(s, 0),
                    KeyCode::Digit2 | KeyCode::Numpad2 => set_active_route(s, 1),
                    KeyCode::Digit3 | KeyCode::Numpad3 => set_active_route(s, 2),
                    _ => {}
                }
            }
            WindowEvent::Resized(size) => {
                s.renderer.resize(size.width, size.height);
                s.view.viewport_w = size.width as f64;
                s.view.viewport_h = size.height as f64;
                s.window.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                let pos = (position.x, position.y);
                // Touchscreen synthesises mouse events on Windows; ignore the
                // pan path while a finger is down so we don't double-actuate.
                if s.dragging && s.touches.is_empty() {
                    if let Some((lx, ly)) = s.last_cursor {
                        let dx = pos.0 - lx;
                        let dy = pos.1 - ly;
                        s.view.pan_screen(dx, dy);
                        s.window.request_redraw();
                    }
                }
                s.cursor = Some(pos);
                s.last_cursor = Some(pos);
            }
            WindowEvent::MouseInput { state: btn_state, button: MouseButton::Left, .. } => {
                if !s.touches.is_empty() {
                    // Touch-derived mouse event; the Touch handler is driving the gesture.
                    return;
                }
                match btn_state {
                    ElementState::Pressed => {
                        s.dragging = true;
                        s.last_cursor = s.cursor;
                        s.mouse_press_at = s.cursor.map(|p| (Instant::now(), p));
                    }
                    ElementState::Released => {
                        s.dragging = false;
                        // If the button went up at roughly the same spot it went
                        // down, treat it as a click — used to add route waypoints.
                        if let (Some((then, press_pos)), Some(cur)) = (s.mouse_press_at, s.cursor) {
                            let dur = Instant::now() - then;
                            let travel = (cur.0 - press_pos.0).hypot(cur.1 - press_pos.1);
                            if dur <= TAP_MAX_DURATION && travel <= TAP_MAX_TRAVEL_PX && s.route_mode {
                                add_route_point_at_screen(s, press_pos);
                            }
                        }
                        s.mouse_press_at = None;
                    }
                }
            }
            WindowEvent::Touch(Touch { id, phase, location, .. }) => {
                let pos = (location.x, location.y);
                let now = Instant::now();
                match phase {
                    TouchPhase::Started => {
                        // Any new touch cancels in-flight mouse drag and inertia.
                        s.dragging = false;
                        s.pan_velocity = None;
                        s.last_inertia_tick = None;
                        s.touches.insert(id, TouchInfo {
                            start_pos: pos,
                            last_pos: pos,
                            started_at: now,
                        });
                        if s.touches.len() > s.peak_touch_count {
                            s.peak_touch_count = s.touches.len();
                        }
                        if s.touches.len() == 1 {
                            // Fresh one-finger gesture — start collecting samples.
                            s.pan_samples.clear();
                            s.pan_samples.push((now, pos));
                        }
                        refresh_pinch_snapshot(s);
                    }
                    TouchPhase::Moved => {
                        let Some(info) = s.touches.get_mut(&id) else { return };
                        let prev = info.last_pos;
                        info.last_pos = pos;
                        match s.touches.len() {
                            1 => {
                                let dx = pos.0 - prev.0;
                                let dy = pos.1 - prev.1;
                                s.view.pan_screen(dx, dy);
                                push_pan_sample(s, now, pos);
                                s.window.request_redraw();
                            }
                            2 => {
                                let pts: Vec<(f64, f64)> = s.touches.values().map(|t| t.last_pos).collect();
                                let new_mid = (
                                    (pts[0].0 + pts[1].0) * 0.5,
                                    (pts[0].1 + pts[1].1) * 0.5,
                                );
                                let new_dist = (pts[0].0 - pts[1].0).hypot(pts[0].1 - pts[1].1);
                                if let Some(prev_p) = s.pinch_prev {
                                    let factor = new_dist / prev_p.distance.max(1.0);
                                    s.view.zoom_about(factor, new_mid.0, new_mid.1);
                                    let dx = new_mid.0 - prev_p.midpoint.0;
                                    let dy = new_mid.1 - prev_p.midpoint.1;
                                    s.view.pan_screen(dx, dy);
                                    s.window.request_redraw();
                                }
                                s.pinch_prev = Some(PinchState { midpoint: new_mid, distance: new_dist });
                                // Cumulative horizontal swipe relative to the gesture's start.
                                // Right (positive dx) = more detail, left = less.
                                if !s.two_finger_swipe_fired {
                                    if let Some(start) = s.two_finger_start {
                                        let net_dx = new_mid.0 - start.midpoint.0;
                                        let net_dy = new_mid.1 - start.midpoint.1;
                                        let pinch_change = (new_dist / start.distance.max(1.0) - 1.0).abs();
                                        if net_dx.abs() >= TWO_FINGER_SWIPE_THRESHOLD_PX
                                            && pinch_change < TWO_FINGER_SWIPE_PINCH_TOLERANCE
                                            && net_dy.abs() < net_dx.abs() * 0.5
                                        {
                                            s.two_finger_swipe_fired = true;
                                            switch_detail(s, if net_dx > 0.0 { 1 } else { -1 });
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    TouchPhase::Ended | TouchPhase::Cancelled => {
                        let info = s.touches.remove(&id);
                        let was_last = s.touches.is_empty();
                        let cancelled = matches!(phase, TouchPhase::Cancelled);
                        if was_last {
                            // Full gesture has ended; decide what kind it was.
                            if !cancelled {
                                if let Some(info) = info {
                                    let dur = now - info.started_at;
                                    let travel = (info.last_pos.0 - info.start_pos.0)
                                        .hypot(info.last_pos.1 - info.start_pos.1);
                                    if s.peak_touch_count == 2 && dur <= TAP_MAX_DURATION && travel <= TAP_MAX_TRAVEL_PX {
                                        // Two-finger tap → zoom out about this finger's start
                                        // (close to the midpoint when both lifted near-simultaneously).
                                        s.view.zoom_about(1.0 / TAP_ZOOM_FACTOR, info.start_pos.0, info.start_pos.1);
                                        s.window.request_redraw();
                                    } else if s.peak_touch_count == 1 && dur <= TAP_MAX_DURATION && travel <= TAP_MAX_TRAVEL_PX {
                                        // Single-finger tap — in route mode it adds a waypoint;
                                        // otherwise it primes / completes a double-tap zoom.
                                        if s.route_mode {
                                            add_route_point_at_screen(s, info.start_pos);
                                            s.last_tap = None;
                                        } else {
                                            let is_double = matches!(
                                                s.last_tap,
                                                Some((then, p))
                                                    if now - then <= DOUBLE_TAP_INTERVAL
                                                        && (info.start_pos.0 - p.0).hypot(info.start_pos.1 - p.1) <= DOUBLE_TAP_RADIUS_PX
                                            );
                                            if is_double {
                                                s.view.zoom_about(TAP_ZOOM_FACTOR, info.start_pos.0, info.start_pos.1);
                                                s.window.request_redraw();
                                                s.last_tap = None;
                                            } else {
                                                s.last_tap = Some((now, info.start_pos));
                                            }
                                        }
                                    } else if s.peak_touch_count == 1 {
                                        // Real drag — maybe launch inertia.
                                        maybe_launch_inertia(s, now);
                                    }
                                }
                            }
                            s.peak_touch_count = 0;
                            s.pan_samples.clear();
                        }
                        refresh_pinch_snapshot(s);
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64,
                    MouseScrollDelta::PixelDelta(p) => p.y / 30.0,
                };
                let factor = (scroll * 0.15).exp();
                let anchor = s.cursor.unwrap_or((s.view.viewport_w * 0.5, s.view.viewport_h * 0.5));
                s.view.zoom_about(factor, anchor.0, anchor.1);
                s.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                render(s);
            }
            _ => {}
        }
    }
}

/// Convert a screen-space tap/click into a lat/lon via the active map's
/// georef polynomial, append it to the *active* route, and log a status line.
fn add_route_point_at_screen(s: &mut AppState, screen: (f64, f64)) {
    let (mx, my) = s.view.screen_to_map(screen.0, screen.1);
    let (px_w, px_h) = s.qct.pixel_dimensions();
    if mx < 0.0 || my < 0.0 || mx > px_w as f64 || my > px_h as f64 {
        eprintln!("route: tap outside the current sheet's pixel extent; ignored");
        return;
    }
    let ll = s.qct.georef.pixel_to_latlon(mx, my);
    let active = s.active_route;
    s.routes[active].add(ll);
    let r = &s.routes[active];
    println!(
        "route {}: +pt #{} ({:.5}, {:.5})  total {:.3} km",
        active + 1,
        r.points.len(),
        ll.lat,
        ll.lon,
        r.total_metres() / 1000.0
    );
    persist_routes(&s.routes);
    s.window.request_redraw();
}

/// Recentre the view on a GPS fix. If the fix lands inside the current sheet we
/// just move the view centre. If it falls outside, we hop to a catalog sheet
/// that covers it — preferring the same scale as the sheet already loaded so
/// following GPS doesn't jolt between 1:50k and 1:25k — and centre there.
fn center_on_fix(s: &mut AppState, fix: sensor::Fix) {
    let ll = qct::LatLon { lat: fix.lat, lon: fix.lon };
    let (px, py) = s.qct.georef.latlon_to_pixel(ll);
    let (px_w, px_h) = s.qct.pixel_dimensions();
    if px >= 0.0 && py >= 0.0 && px <= px_w as f64 && py <= px_h as f64 {
        s.view.center_x = px;
        s.view.center_y = py;
        s.off_grid_warned = false;
        s.window.request_redraw();
        return;
    }

    // Off the current sheet — build an ordered list of covering candidates and
    // try each. The catalog bbox is axis-aligned in lat/lon while OS sheets are
    // grid-rectangular, so a bbox hit can be a false positive (the point lands
    // in a neighbour's bbox but outside its pixels). load_sheet_and_center does
    // the real pixel-bounds test, so we fall through to the next candidate until
    // one genuinely contains the fix. Resolve to owned paths first to end the
    // immutable catalog borrow before the mutable load.
    let candidates: Vec<std::path::PathBuf> = {
        let Some(cat) = s.catalog.as_ref() else {
            eprintln!(
                "gps: fix ({:.5}, {:.5}) is off the current sheet and no catalog is loaded",
                fix.lat, fix.lon
            );
            return;
        };
        let covering = cat.find_covering(fix.lat, fix.lon);
        if covering.is_empty() {
            warn_off_grid(s, fix);
            return;
        }
        let cur_scale = s.qct.header.scale.as_str();
        // Same-scale Map sheets first (smallest-area first within each group),
        // then other Map sheets, then anything else.
        let mut ordered: Vec<std::path::PathBuf> = Vec::new();
        let mut push_group = |pred: &dyn Fn(&&catalog::MapEntry) -> bool| {
            for e in covering.iter().filter(|e| pred(e)) {
                if e.path != s.current_path && !ordered.contains(&e.path) {
                    ordered.push(e.path.clone());
                }
            }
        };
        push_group(&|e| e.kind == "Map" && e.scale == cur_scale);
        push_group(&|e| e.kind == "Map");
        push_group(&|_| true);
        ordered
    };

    for path in candidates {
        if load_sheet_and_center(s, path.clone(), ll) {
            println!("gps: following onto {} — {}", path.display(), s.qct.header.long_title);
            s.off_grid_warned = false;
            return;
        }
    }
    warn_off_grid(s, fix);
}

/// Print the "no sheet actually covers this fix" warning at most once per
/// off-grid stretch, so a stationary off-map position doesn't spam the console.
fn warn_off_grid(s: &mut AppState, fix: sensor::Fix) {
    if !s.off_grid_warned {
        eprintln!(
            "gps: no sheet's pixels contain ({:.5}, {:.5}) — staying put (press [ / ] to browse)",
            fix.lat, fix.lon
        );
        s.off_grid_warned = true;
    }
}

/// Load a new sheet, rebuild its tile cache, and centre the view on `ll`. Keeps
/// the current zoom (same-scale hops look seamless). Returns false on open
/// failure or if the sheet turns out not to contain `ll` after all.
fn load_sheet_and_center(s: &mut AppState, new_path: std::path::PathBuf, ll: qct::LatLon) -> bool {
    let new_qct = match qct::Qct::open(&new_path) {
        Ok(q) => Arc::new(q),
        Err(e) => {
            eprintln!("gps: open {}: {e}", new_path.display());
            return false;
        }
    };
    let (cx, cy) = new_qct.georef.latlon_to_pixel(ll);
    let (px_w, px_h) = new_qct.pixel_dimensions();
    if !(cx >= 0.0 && cy >= 0.0 && cx <= px_w as f64 && cy <= px_h as f64) {
        eprintln!("gps: {} does not actually contain the fix; skipping", new_path.display());
        return false;
    }
    s.cache = TileCache::new(
        new_qct.clone(),
        s.renderer.device.clone(),
        s.renderer.queue.clone(),
        s.renderer.tile_bind_group_layout.clone(),
        s.renderer.sampler.clone(),
        TILE_CACHE_SIZE,
    );
    s.view.center_x = cx;
    s.view.center_y = cy;
    s.qct = new_qct;
    s.current_path = new_path;
    s.window.set_title(&format!("qct-view — {}", s.qct.header.long_title));
    s.window.request_redraw();
    true
}

/// Switch which route receives edits. Status print includes the destination
/// slot's current waypoint count so the user knows what they're editing.
fn set_active_route(s: &mut AppState, slot: usize) {
    if slot >= MAX_ROUTES || s.active_route == slot {
        return;
    }
    s.active_route = slot;
    let r = &s.routes[slot];
    println!(
        "active: route {} ({} pt, {:.3} km)",
        slot + 1,
        r.points.len(),
        r.total_metres() / 1000.0
    );
    s.window.request_redraw();
}

/// Best-effort GPX write of all routes. Logs failures and continues — losing
/// autosave to a transient I/O error shouldn't crash the viewer.
fn persist_routes(routes: &[Route; MAX_ROUTES]) {
    let path = std::path::Path::new(ROUTE_FILE);
    if let Err(e) = route::save_gpx(routes, path) {
        eprintln!("WARN: route save to {ROUTE_FILE} failed: {e}");
    }
}

/// Open the DEM directory if it exists. Missing directory and parse failures
/// are not fatal — the viewer just disables the elevation feature.
fn load_dem() -> Option<Arc<dem::Dem>> {
    let path = std::path::Path::new(DEM_DIR);
    if !path.exists() {
        eprintln!("DEM: {DEM_DIR} not found — elevation profile disabled");
        return None;
    }
    match dem::Dem::open(path) {
        Ok(d) => {
            println!("DEM: indexed {} OS Terrain 50 tiles from {}", d.tile_count(), DEM_DIR);
            Some(Arc::new(d))
        }
        Err(e) => {
            eprintln!("DEM: failed to open {DEM_DIR}: {e}");
            None
        }
    }
}

/// Sample elevation along the current route at PROFILE_STEP_M intervals via
/// haversine-based linear interpolation between consecutive waypoints. Each
/// sample is `(cumulative_distance_m, optional_elevation_m)`.
fn sample_route_elevations(route: &Route, dem: &dem::Dem) -> Vec<(f64, Option<f64>)> {
    let mut samples: Vec<(f64, Option<f64>)> = Vec::new();
    if route.points.len() < 2 {
        return samples;
    }
    let mut total = 0.0;
    samples.push((0.0, dem.elevation_m(route.points[0])));
    for w in route.points.windows(2) {
        let (a, b) = (w[0], w[1]);
        let seg = route::haversine_m(a, b);
        if seg <= 0.0 {
            continue;
        }
        let mut along = PROFILE_STEP_M;
        while along < seg {
            let t = along / seg;
            let p = qct::LatLon {
                lat: a.lat + (b.lat - a.lat) * t,
                lon: a.lon + (b.lon - a.lon) * t,
            };
            samples.push((total + along, dem.elevation_m(p)));
            along += PROFILE_STEP_M;
        }
        total += seg;
        samples.push((total, dem.elevation_m(b)));
    }
    samples
}

/// Build per-route elevation series for every non-empty route slot, compute
/// totals, log a one-line summary per route, and write a single PNG that
/// overlays all the profiles on shared axes.
fn write_route_profile(s: &mut AppState) {
    let Some(dem) = s.dem.as_ref() else {
        eprintln!("profile: DEM not loaded; cannot compute elevation");
        return;
    };
    let mut series: Vec<RouteSeries> = Vec::new();
    for (slot, route) in s.routes.iter().enumerate() {
        if route.points.len() < 2 {
            continue;
        }
        let samples = sample_route_elevations(route, dem);
        let valid: Vec<(f64, f64)> = samples.iter().filter_map(|(d, e)| e.map(|v| (*d, v))).collect();
        let missing = samples.len() - valid.len();
        if valid.is_empty() {
            eprintln!("profile: route {} has no DEM data — skipping", slot + 1);
            continue;
        }
        let mut ascent = 0.0;
        let mut descent = 0.0;
        for w in valid.windows(2) {
            let dz = w[1].1 - w[0].1;
            if dz > 0.0 { ascent += dz } else { descent -= dz }
        }
        let total_km = route.total_metres() / 1000.0;
        let ele_min = valid.iter().map(|(_, e)| *e).fold(f64::INFINITY, f64::min);
        let ele_max = valid.iter().map(|(_, e)| *e).fold(f64::NEG_INFINITY, f64::max);
        println!(
            "profile route {}: {} samples ({} missing)  total {:.3} km  asc {:.0} m  desc {:.0} m  ele {:.0}–{:.0} m",
            slot + 1, samples.len(), missing, total_km, ascent, descent, ele_min, ele_max
        );
        series.push(RouteSeries { slot, samples: valid, ele_min, ele_max });
    }
    if series.is_empty() {
        eprintln!("profile: no eligible routes (need ≥2 waypoints and DEM coverage)");
        return;
    }
    let img = render_profile_image(&series);
    if let Err(e) = img.save(std::path::Path::new(PROFILE_FILE)) {
        eprintln!("profile: PNG write failed: {e}");
    } else {
        println!("profile: wrote {PROFILE_FILE}");
    }
    // Upload the chart image as a texture and stash the bind group so the
    // render path picks it up. Esc or another P press will clear it.
    s.profile_overlay = Some(upload_overlay_texture(s, &img));
    s.window.request_redraw();
}

/// Upload an in-memory RGB image as a GPU texture and return the bind group
/// ready to bind under the overlay pipeline. The texture lifetime is held
/// transitively via the bind group, so the caller only needs to keep the
/// returned `Arc<BindGroup>` alive.
fn upload_overlay_texture(
    s: &AppState,
    img: &image::ImageBuffer<image::Rgb<u8>, Vec<u8>>,
) -> Arc<wgpu::BindGroup> {
    let w = img.width();
    let h = img.height();
    // wgpu wants RGBA; pad the RGB buffer with a full-opacity alpha channel.
    let mut rgba: Vec<u8> = Vec::with_capacity((w * h * 4) as usize);
    for px in img.pixels() {
        rgba.push(px[0]);
        rgba.push(px[1]);
        rgba.push(px[2]);
        rgba.push(0xFF);
    }
    let texture = s.renderer.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("overlay tex"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    s.renderer.queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(4 * w),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = s.renderer.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("overlay bg"),
        layout: &s.renderer.tile_bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&s.renderer.sampler) },
        ],
    });
    Arc::new(bind_group)
}

/// NDC vertex positions and UVs for the centred profile-overlay quad sized
/// to fit ~85% of the smaller window dimension while preserving the chart's
/// PROFILE_W × PROFILE_H aspect ratio. Recomputed per frame so resizes work.
fn overlay_quad_vertices(viewport_w: f64, viewport_h: f64) -> [gpu::OverlayVertex; 6] {
    let max_w = viewport_w * 0.85;
    let max_h = viewport_h * 0.85;
    let aspect = PROFILE_W as f64 / PROFILE_H as f64;
    let mut w_screen = max_w;
    let mut h_screen = w_screen / aspect;
    if h_screen > max_h {
        h_screen = max_h;
        w_screen = h_screen * aspect;
    }
    let x0 = (viewport_w - w_screen) * 0.5;
    let y0 = (viewport_h - h_screen) * 0.5;
    let x1 = x0 + w_screen;
    let y1 = y0 + h_screen;
    let to_ndc = |sx: f64, sy: f64| -> [f32; 2] {
        [
            ((sx / viewport_w) * 2.0 - 1.0) as f32,
            (1.0 - (sy / viewport_h) * 2.0) as f32,
        ]
    };
    let tl = gpu::OverlayVertex { pos: to_ndc(x0, y0), uv: [0.0, 0.0] };
    let tr = gpu::OverlayVertex { pos: to_ndc(x1, y0), uv: [1.0, 0.0] };
    let bl = gpu::OverlayVertex { pos: to_ndc(x0, y1), uv: [0.0, 1.0] };
    let br = gpu::OverlayVertex { pos: to_ndc(x1, y1), uv: [1.0, 1.0] };
    [tl, tr, bl, bl, tr, br]
}

/// One per-route series consumed by the multi-route profile renderer. Slot
/// determines the colour via ROUTE_COLORS; samples are (distance_m, elevation_m).
struct RouteSeries {
    slot: usize,
    samples: Vec<(f64, f64)>,
    ele_min: f64,
    ele_max: f64,
}

/// Width and height of the profile chart image, in pixels.
const PROFILE_W: u32 = 1200;
const PROFILE_H: u32 = 400;

/// Render the comparison elevation profile into an in-memory RGB image.
/// Returned separately so callers can both save to disk and upload to GPU
/// for the in-window overlay.
fn render_profile_image(series: &[RouteSeries]) -> image::ImageBuffer<image::Rgb<u8>, Vec<u8>> {
    use image::{ImageBuffer, Rgb};
    const W: u32 = PROFILE_W;
    const H: u32 = PROFILE_H;
    const MARGIN_L: i32 = 70;
    const MARGIN_R: i32 = 20;
    const MARGIN_T: i32 = 20;
    const MARGIN_B: i32 = 45;
    let mut img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_pixel(W, H, Rgb([255, 255, 255]));
    let chart_x0 = MARGIN_L;
    let chart_y0 = MARGIN_T;
    let chart_x1 = W as i32 - MARGIN_R;
    let chart_y1 = H as i32 - MARGIN_B;
    let chart_w = chart_x1 - chart_x0;
    let chart_h = chart_y1 - chart_y0;

    // Shared axes encompass every series.
    let dist_max_m = series
        .iter()
        .map(|s| s.samples.last().map(|x| x.0).unwrap_or(0.0))
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let ele_min = series.iter().map(|s| s.ele_min).fold(f64::INFINITY, f64::min);
    let ele_max = series.iter().map(|s| s.ele_max).fold(f64::NEG_INFINITY, f64::max);
    let span = (ele_max - ele_min).max(1.0);
    let pad = span * 0.05;
    let y_min = ele_min - pad;
    let y_max = ele_max + pad;

    let grid = Rgb([220, 220, 220]);
    let axis = Rgb([80, 80, 80]);
    let text = Rgb([60, 60, 60]);

    // Pick "nice" tick steps so labels land on round numbers — base step from
    // the range divided by ~5 target ticks, snapped to {1,2,5}·10ⁿ.
    let x_step = nice_step(dist_max_m / 5.0);
    let y_step = nice_step((y_max - y_min) / 5.0);
    let dist_unit_km = dist_max_m >= 1000.0;

    // Vertical (distance) gridlines + bottom-axis labels.
    let mut tick = 0.0_f64;
    while tick <= dist_max_m + 1e-6 {
        let fx = tick / dist_max_m;
        let x = chart_x0 + (fx * chart_w as f64).round() as i32;
        draw_vline(&mut img, x, chart_y0, chart_y1, grid);
        let label = if dist_unit_km {
            format!("{:.1}km", tick / 1000.0)
        } else {
            format!("{:.0}m", tick)
        };
        let text_w = text_width(&label, 2);
        draw_text(&mut img, x - text_w / 2, chart_y1 + 8, 2, &label, text);
        tick += x_step;
    }

    // Horizontal (elevation) gridlines + left-axis labels. Snap the first
    // tick to a multiple of y_step at or below y_min.
    let mut tick = (y_min / y_step).floor() * y_step;
    while tick <= y_max + 1e-6 {
        if tick >= y_min - 1e-6 {
            let fy = (tick - y_min) / (y_max - y_min);
            let y = chart_y1 - (fy * chart_h as f64).round() as i32;
            draw_hline(&mut img, chart_x0, chart_x1, y, grid);
            let label = format!("{:.0}m", tick);
            let text_w = text_width(&label, 2);
            draw_text(&mut img, chart_x0 - text_w - 6, y - 7, 2, &label, text);
        }
        tick += y_step;
    }

    // Axes drawn on top of the grid so they stand out.
    draw_vline(&mut img, chart_x0, chart_y0, chart_y1, axis);
    draw_hline(&mut img, chart_x0, chart_x1, chart_y1, axis);

    // Elevation polylines — one per series, in its slot colour.
    let to_px = |d: f64, e: f64| -> (i32, i32) {
        let fx = d / dist_max_m;
        let fy = (e - y_min) / (y_max - y_min);
        let x = chart_x0 + (fx * chart_w as f64).round() as i32;
        let y = chart_y1 - (fy * chart_h as f64).round() as i32;
        (x, y)
    };
    for s in series {
        let (active_color, _) = ROUTE_COLORS[s.slot];
        let c = Rgb([
            (active_color[0] * 255.0) as u8,
            (active_color[1] * 255.0) as u8,
            (active_color[2] * 255.0) as u8,
        ]);
        for w in s.samples.windows(2) {
            let (x0, y0) = to_px(w[0].0, w[0].1);
            let (x1, y1) = to_px(w[1].0, w[1].1);
            draw_line(&mut img, x0, y0, x1, y1, c);
            // Add a parallel pixel below to bump line thickness to 2 — still
            // narrow enough to keep the comparison readable when polylines cross.
            draw_line(&mut img, x0, y0 + 1, x1, y1 + 1, c);
        }
    }

    // Legend: colored swatch + slot digit, stacked in the top-right corner.
    let legend_x = chart_x1 - 90;
    let legend_y = chart_y0 + 6;
    for (i, s) in series.iter().enumerate() {
        let (active_color, _) = ROUTE_COLORS[s.slot];
        let c = Rgb([
            (active_color[0] * 255.0) as u8,
            (active_color[1] * 255.0) as u8,
            (active_color[2] * 255.0) as u8,
        ]);
        let row_y = legend_y + (i as i32) * 16;
        // 16x12 swatch
        for dy in 0..12 {
            for dx in 0..16 {
                put_px(&mut img, legend_x + dx, row_y + dy, c);
            }
        }
        let label = format!("{}", s.slot + 1);
        draw_text(&mut img, legend_x + 22, row_y - 1, 2, &label, text);
    }
    img
}


/// Snap an arbitrary positive step to the nearest "nice" value of the form
/// {1, 2, 5} × 10ⁿ. Used to keep axis tick labels on round numbers.
fn nice_step(raw: f64) -> f64 {
    if raw <= 0.0 {
        return 1.0;
    }
    let exp = raw.log10().floor();
    let mantissa = raw / 10f64.powf(exp);
    let snapped = if mantissa < 1.5 { 1.0 }
        else if mantissa < 3.5 { 2.0 }
        else if mantissa < 7.5 { 5.0 }
        else { 10.0 };
    snapped * 10f64.powf(exp)
}

/// 5×7 bitmap glyph data for digits and a handful of letters. Each row is a
/// `u8` whose low 5 bits are pixel set/clear, MSB = leftmost pixel. Glyphs
/// not in this table render as blanks (intentional — keeps `draw_text` from
/// panicking on stray characters).
fn glyph(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b00100, 0b00100, 0b00100],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '.' => [0, 0, 0, 0, 0, 0, 0b00100],
        'k' => [0b10000, 0b10000, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010],
        'm' => [0, 0, 0b11010, 0b10101, 0b10101, 0b10101, 0b10101],
        '-' => [0, 0, 0, 0b01110, 0, 0, 0],
        _ => [0; 7],
    }
}

/// Total pixel width that `draw_text` will produce for `text` at this scale.
fn text_width(text: &str, scale: i32) -> i32 {
    (text.chars().count() as i32) * 6 * scale - scale
}

/// Draw a string at top-left (x, y), scale = pixels per glyph pixel. Glyphs
/// are 5 wide × 7 tall, separated by a 1-glyph-pixel column for spacing.
fn draw_text(
    img: &mut image::ImageBuffer<image::Rgb<u8>, Vec<u8>>,
    x: i32,
    y: i32,
    scale: i32,
    text: &str,
    c: image::Rgb<u8>,
) {
    let mut cx = x;
    for ch in text.chars() {
        let g = glyph(ch);
        for (row_idx, row) in g.iter().enumerate() {
            for col in 0..5i32 {
                let bit = (row >> (4 - col)) & 1;
                if bit == 1 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            put_px(img, cx + col * scale + dx, y + row_idx as i32 * scale + dy, c);
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn put_px(img: &mut image::ImageBuffer<image::Rgb<u8>, Vec<u8>>, x: i32, y: i32, c: image::Rgb<u8>) {
    if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
        img.put_pixel(x as u32, y as u32, c);
    }
}

fn draw_hline(img: &mut image::ImageBuffer<image::Rgb<u8>, Vec<u8>>, x0: i32, x1: i32, y: i32, c: image::Rgb<u8>) {
    for x in x0..=x1 {
        put_px(img, x, y, c);
    }
}

fn draw_vline(img: &mut image::ImageBuffer<image::Rgb<u8>, Vec<u8>>, x: i32, y0: i32, y1: i32, c: image::Rgb<u8>) {
    for y in y0..=y1 {
        put_px(img, x, y, c);
    }
}

/// Bresenham line for the elevation polyline. Renders 1-pixel-wide; thicker
/// strokes would be nicer but a 1-pixel polyline is plenty readable at this
/// chart size.
fn draw_line(img: &mut image::ImageBuffer<image::Rgb<u8>, Vec<u8>>, mut x0: i32, mut y0: i32, x1: i32, y1: i32, c: image::Rgb<u8>) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        put_px(img, x0, y0, c);
        if x0 == x1 && y0 == y1 { break }
        let e2 = 2 * err;
        if e2 >= dy { err += dy; x0 += sx; }
        if e2 <= dx { err += dx; y0 += sy; }
    }
}

/// Build the drawable geometry for *all* non-empty routes. Each segment is a
/// quad extruded perpendicular by half the line width; each waypoint is a
/// small square marker. Per-vertex colour lets one draw call render all three
/// route slots with their distinct (active/inactive) shades.
fn build_route_geometry(s: &AppState) -> Vec<RouteVertex> {
    const LINE_HALF_WIDTH_PX: f64 = 3.0;
    const MARKER_HALF_SIZE_PX: f64 = 6.0;
    let mut out: Vec<RouteVertex> = Vec::new();
    let viewport_w = s.view.viewport_w.max(1.0);
    let viewport_h = s.view.viewport_h.max(1.0);
    let screen_to_ndc = |sp: (f64, f64)| -> [f32; 2] {
        [
            ((sp.0 / viewport_w) * 2.0 - 1.0) as f32,
            (1.0 - (sp.1 / viewport_h) * 2.0) as f32,
        ]
    };
    let push = |out: &mut Vec<RouteVertex>, sp: (f64, f64), color: [f32; 3]| {
        out.push(RouteVertex { pos: screen_to_ndc(sp), color });
    };

    for (slot, route) in s.routes.iter().enumerate() {
        if route.points.is_empty() {
            continue;
        }
        let (active_color, inactive_color) = ROUTE_COLORS[slot];
        let color = if slot == s.active_route { active_color } else { inactive_color };
        let screen_pts: Vec<(f64, f64)> = route
            .points
            .iter()
            .map(|ll| {
                let (mx, my) = s.qct.georef.latlon_to_pixel(*ll);
                s.view.map_to_screen(mx, my)
            })
            .collect();
        // Thick segments.
        for w in screen_pts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let dx = b.0 - a.0;
            let dy = b.1 - a.1;
            let len = dx.hypot(dy);
            if len < 1e-6 {
                continue;
            }
            let nx = -dy / len * LINE_HALF_WIDTH_PX;
            let ny = dx / len * LINE_HALF_WIDTH_PX;
            let a0 = (a.0 + nx, a.1 + ny);
            let a1 = (a.0 - nx, a.1 - ny);
            let b0 = (b.0 + nx, b.1 + ny);
            let b1 = (b.0 - nx, b.1 - ny);
            push(&mut out, a0, color);
            push(&mut out, b0, color);
            push(&mut out, a1, color);
            push(&mut out, a1, color);
            push(&mut out, b0, color);
            push(&mut out, b1, color);
        }
        // Marker squares.
        for p in &screen_pts {
            let m = MARKER_HALF_SIZE_PX;
            let tl = (p.0 - m, p.1 - m);
            let tr = (p.0 + m, p.1 - m);
            let bl = (p.0 - m, p.1 + m);
            let br = (p.0 + m, p.1 + m);
            push(&mut out, tl, color);
            push(&mut out, tr, color);
            push(&mut out, bl, color);
            push(&mut out, bl, color);
            push(&mut out, tr, color);
            push(&mut out, br, color);
        }
    }
    out
}

/// Append a "you are here" marker for the latest GPS fix to the route vertex
/// stream (it shares the route pipeline: NDC triangles, per-vertex colour). The
/// marker is a white halo disc with a blue centre disc on top, so it reads
/// against both light and dark map backgrounds. If the fix isn't on the current
/// sheet the marker projects off-screen and is harmlessly clipped.
fn append_gps_marker(out: &mut Vec<RouteVertex>, s: &AppState, fix: sensor::Fix) {
    let ll = qct::LatLon { lat: fix.lat, lon: fix.lon };
    let (mx, my) = s.qct.georef.latlon_to_pixel(ll);
    let center = s.view.map_to_screen(mx, my);
    let viewport_w = s.view.viewport_w.max(1.0);
    let viewport_h = s.view.viewport_h.max(1.0);
    let screen_to_ndc = |sp: (f64, f64)| -> [f32; 2] {
        [
            ((sp.0 / viewport_w) * 2.0 - 1.0) as f32,
            (1.0 - (sp.1 / viewport_h) * 2.0) as f32,
        ]
    };
    // (radius_px, colour), drawn outer→inner so the centre sits on top. Built
    // in screen pixels then converted per-vertex to NDC, so it stays circular
    // regardless of window aspect ratio.
    const SEGMENTS: usize = 24;
    let rings: [(f64, [f32; 3]); 2] = [
        (11.0, [1.0, 1.0, 1.0]),   // white halo
        (8.0, [0.10, 0.45, 0.95]), // blue centre
    ];
    for (radius, color) in rings {
        for i in 0..SEGMENTS {
            let a0 = (i as f64) / (SEGMENTS as f64) * std::f64::consts::TAU;
            let a1 = ((i + 1) as f64) / (SEGMENTS as f64) * std::f64::consts::TAU;
            let p0 = (center.0 + radius * a0.cos(), center.1 + radius * a0.sin());
            let p1 = (center.0 + radius * a1.cos(), center.1 + radius * a1.sin());
            out.push(RouteVertex { pos: screen_to_ndc(center), color });
            out.push(RouteVertex { pos: screen_to_ndc(p0), color });
            out.push(RouteVertex { pos: screen_to_ndc(p1), color });
        }
    }
}

/// Recompute the two-finger reference pinch state from the current touch set.
/// Call this whenever a touch starts or ends so the *next* `Moved` event has
/// the correct baseline. Also manages the swipe gesture's start anchor and
/// fired flag.
fn refresh_pinch_snapshot(s: &mut AppState) {
    if s.touches.len() == 2 {
        let pts: Vec<(f64, f64)> = s.touches.values().map(|t| t.last_pos).collect();
        let state = PinchState {
            midpoint: ((pts[0].0 + pts[1].0) * 0.5, (pts[0].1 + pts[1].1) * 0.5),
            distance: (pts[0].0 - pts[1].0).hypot(pts[0].1 - pts[1].1),
        };
        s.pinch_prev = Some(state);
        if s.two_finger_start.is_none() {
            s.two_finger_start = Some(state);
        }
    } else {
        s.pinch_prev = None;
        s.two_finger_start = None;
        s.two_finger_swipe_fired = false;
    }
}

/// Append a one-finger motion sample and drop anything older than the velocity
/// window, so the next launch sees only the recent flick.
fn push_pan_sample(s: &mut AppState, now: Instant, pos: (f64, f64)) {
    s.pan_samples.push((now, pos));
    let cutoff = now - TOUCH_VELOCITY_WINDOW;
    while s.pan_samples.first().map_or(false, |(t, _)| *t < cutoff) {
        s.pan_samples.remove(0);
    }
}

/// Compute the lift-off velocity from the recent sample window and, if it's
/// fast enough, kick off the inertial pan.
fn maybe_launch_inertia(s: &mut AppState, now: Instant) {
    if s.pan_samples.len() < 2 {
        return;
    }
    let (t0, p0) = s.pan_samples[0];
    let (t1, p1) = *s.pan_samples.last().unwrap();
    let dt = (t1 - t0).as_secs_f64();
    if dt < 0.005 {
        return;
    }
    let vx = (p1.0 - p0.0) / dt;
    let vy = (p1.1 - p0.1) / dt;
    if vx.hypot(vy) < INERTIA_MIN_LAUNCH_PX_S {
        return;
    }
    s.pan_velocity = Some((vx, vy));
    s.last_inertia_tick = Some(now);
    s.window.request_redraw();
    let _ = t1; // silence unused warning in case the optimiser folds this out
}

/// Advance any active inertial pan by the elapsed wall clock. Called from the
/// render path so it ticks alongside other per-frame work.
fn tick_inertia(s: &mut AppState) {
    let Some((vx, vy)) = s.pan_velocity else { return };
    let now = Instant::now();
    let last = s.last_inertia_tick.unwrap_or(now);
    let dt = (now - last).as_secs_f64().max(0.0);
    s.last_inertia_tick = Some(now);

    let dx = vx * dt;
    let dy = vy * dt;
    if dx != 0.0 || dy != 0.0 {
        s.view.pan_screen(dx, dy);
    }

    let decay = INERTIA_DECAY_PER_S.powf(dt);
    let new_vx = vx * decay;
    let new_vy = vy * decay;
    if new_vx.hypot(new_vy) < INERTIA_STOP_PX_S {
        s.pan_velocity = None;
        s.last_inertia_tick = None;
    } else {
        s.pan_velocity = Some((new_vx, new_vy));
        s.window.request_redraw();
    }
}

/// Geometric-mean map pixels per degree near `ll`, used to keep the visible
/// real-world area constant across detail switches. Returns 0.0 if the local
/// jacobian is degenerate so the caller can skip rescaling.
fn pixels_per_degree(q: &qct::Qct, ll: qct::LatLon) -> f64 {
    let eps = 0.001; // ~111 m of latitude; well within polynomial linearity
    let (x0, y0) = q.georef.latlon_to_pixel(ll);
    let (x_lat, y_lat) = q.georef.latlon_to_pixel(qct::LatLon { lat: ll.lat + eps, lon: ll.lon });
    let (x_lon, y_lon) = q.georef.latlon_to_pixel(qct::LatLon { lat: ll.lat, lon: ll.lon + eps });
    let d_lat = ((x_lat - x0).powi(2) + (y_lat - y0).powi(2)).sqrt() / eps;
    let d_lon = ((x_lon - x0).powi(2) + (y_lon - y0).powi(2)).sqrt() / eps;
    (d_lat * d_lon).sqrt()
}

/// Swap the loaded map for the next sheet in the catalog's detail ladder at the
/// current view-centre lat/lon. `direction = +1` = smaller-area sheet (more
/// detail), `-1` = larger-area sheet (less detail). The view's lat/lon centre is
/// preserved; zoom is kept as-is.
fn switch_detail(s: &mut AppState, direction: i32) {
    let Some(catalog) = s.catalog.as_ref() else {
        eprintln!("no catalog loaded; cannot switch detail level");
        return;
    };
    let centre_ll = s.qct.georef.pixel_to_latlon(s.view.center_x, s.view.center_y);
    let covering = catalog.find_covering(centre_ll.lat, centre_ll.lon);
    if covering.is_empty() {
        eprintln!(
            "no sheets cover ({:.4}, {:.4})",
            centre_ll.lat, centre_ll.lon
        );
        return;
    }
    let current_lc = s.current_path.to_string_lossy().to_lowercase();
    let current_idx = covering
        .iter()
        .position(|e| e.path.to_string_lossy().to_lowercase() == current_lc);
    let new_idx: i32 = match current_idx {
        Some(i) => i as i32 + direction,
        None => {
            if direction > 0 { 0 } else { covering.len() as i32 - 1 }
        }
    };
    if new_idx < 0 || new_idx >= covering.len() as i32 {
        eprintln!(
            "no {} sheet at ({:.4}, {:.4})",
            if direction > 0 { "more detailed" } else { "less detailed" },
            centre_ll.lat, centre_ll.lon
        );
        return;
    }
    let new_path = covering[new_idx as usize].path.clone();
    let new_title = covering[new_idx as usize].title.clone();
    println!(
        "switching to: {} — {}",
        new_path.display(),
        new_title
    );
    let new_qct = match qct::Qct::open(&new_path) {
        Ok(q) => Arc::new(q),
        Err(e) => {
            eprintln!("open {}: {e}", new_path.display());
            return;
        }
    };
    // Preserve real-world visible area across the swap. Measure each sheet's
    // map-pixels-per-degree at the centre and rescale zoom so screen-pixels-per-
    // degree stays the same. Geometric mean of lat/lon scales handles anisotropy.
    let old_ppd = pixels_per_degree(&s.qct, centre_ll);
    let new_ppd = pixels_per_degree(&new_qct, centre_ll);
    if old_ppd > 0.0 && new_ppd > 0.0 {
        let old_zoom = s.view.zoom;
        let requested = old_zoom * old_ppd / new_ppd;
        s.view.zoom = requested.clamp(1.0 / 256.0, 8.0);
        println!(
            "zoom {old_zoom:.4} -> {:.4} (requested {requested:.4}; old_ppd {old_ppd:.0}, new_ppd {new_ppd:.0})",
            s.view.zoom
        );
    }

    let (new_cx, new_cy) = new_qct.georef.latlon_to_pixel(centre_ll);
    let (px_w, px_h) = new_qct.pixel_dimensions();
    if new_cx < 0.0 || new_cy < 0.0 || new_cx > px_w as f64 || new_cy > px_h as f64 {
        eprintln!(
            "WARN: lat/lon falls outside new sheet bounds ({}x{}); centring on sheet middle",
            px_w, px_h
        );
        s.view.center_x = px_w as f64 * 0.5;
        s.view.center_y = px_h as f64 * 0.5;
    } else {
        s.view.center_x = new_cx;
        s.view.center_y = new_cy;
    }
    s.cache = TileCache::new(
        new_qct.clone(),
        s.renderer.device.clone(),
        s.renderer.queue.clone(),
        s.renderer.tile_bind_group_layout.clone(),
        s.renderer.sampler.clone(),
        TILE_CACHE_SIZE,
    );
    s.qct = new_qct;
    s.current_path = new_path;
    s.window.set_title(&format!("qct-view — {}", s.qct.header.long_title));
    s.window.request_redraw();
}

fn render(s: &mut AppState) {
    let t0 = Instant::now();
    tick_inertia(s);
    s.cache.tick();

    let frame = match s.renderer.surface.get_current_texture() {
        Ok(f) => f,
        Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
            let size = s.window.inner_size();
            s.renderer.resize(size.width, size.height);
            return;
        }
        Err(e) => {
            eprintln!("acquire frame: {e}");
            return;
        }
    };
    let view_tex = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());

    s.renderer.upload_view(ViewUniform::from_view(&s.view));

    let ((mut tx0, mut ty0), (mut tx1, mut ty1)) = s.view.visible_tile_range(
        qct::TILE_SIZE as u32,
        s.qct.header.tile_width,
        s.qct.header.tile_height,
        1,
    );

    // Cap the iteration window. At extreme zoom-out we'd otherwise enumerate
    // hundreds of thousands of tiles. Until LOD lands in Phase 6, just centre
    // a 100x100 (=10k tiles) window of work on the view centre.
    let cx_tile = s.view.center_x / qct::TILE_SIZE as f64;
    let cy_tile = s.view.center_y / qct::TILE_SIZE as f64;
    // 2*MAX_HALF+1 candidates per axis. Keep (2*MAX_HALF+1)² < TILE_CACHE_SIZE
    // so the LRU never evicts a tile inside the current visible iteration window.
    const MAX_HALF: i32 = 40;
    if tx1 - tx0 > 2 * MAX_HALF {
        let c = cx_tile.round() as i32;
        tx0 = (c - MAX_HALF).max(0);
        tx1 = (c + MAX_HALF).min(s.qct.header.tile_width as i32 - 1);
    }
    if ty1 - ty0 > 2 * MAX_HALF {
        let c = cy_tile.round() as i32;
        ty0 = (c - MAX_HALF).max(0);
        ty1 = (c + MAX_HALF).min(s.qct.header.tile_height as i32 - 1);
    }

    let mut candidates: Vec<(i32, i32, f64)> = Vec::new();
    if tx0 <= tx1 && ty0 <= ty1 {
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                if tx < 0 || ty < 0 {
                    continue;
                }
                if (tx as u32) >= s.qct.header.tile_width
                    || (ty as u32) >= s.qct.header.tile_height
                {
                    continue;
                }
                let dx = tx as f64 + 0.5 - cx_tile;
                let dy = ty as f64 + 0.5 - cy_tile;
                candidates.push((tx, ty, dx * dx + dy * dy));
            }
        }
    }
    candidates.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));

    // Each tile decode is synchronous on the main thread; keep this small so
    // the window stays responsive while tiles stream in progressively.
    const MAX_UPLOADS_PER_FRAME: usize = 8;
    let mut new_uploads = 0usize;
    let mut more_to_load = false;
    let mut instances: Vec<TileInstance> = Vec::new();
    let mut bind_groups: Vec<Arc<wgpu::BindGroup>> = Vec::new();
    for (tx, ty, _) in &candidates {
        let txu = *tx as u32;
        let tyu = *ty as u32;
        let bg = if s.cache.contains(txu, tyu) {
            s.cache.try_get(txu, tyu)
        } else if new_uploads < MAX_UPLOADS_PER_FRAME {
            new_uploads += 1;
            s.cache.get_or_upload(txu, tyu)
        } else {
            more_to_load = true;
            None
        };
        if let Some(bg) = bg {
            instances.push(TileInstance {
                origin: [(tx * qct::TILE_SIZE as i32) as f32, (ty * qct::TILE_SIZE as i32) as f32],
                size: [qct::TILE_SIZE as f32, qct::TILE_SIZE as f32],
            });
            bind_groups.push(bg);
        }
    }

    let instance_buf = if !instances.is_empty() {
        Some(s.renderer.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tile instances"),
            contents: cast_slice(&instances),
            usage: wgpu::BufferUsages::VERTEX,
        }))
    } else {
        None
    };

    // Build route geometry CPU-side (NDC vertices). Allocated outside the
    // render pass so its buffer outlives the borrows the pass holds.
    let mut route_verts: Vec<RouteVertex> = if s.routes.iter().any(|r| !r.points.is_empty()) {
        build_route_geometry(s)
    } else {
        Vec::new()
    };
    // Draw the GPS "you are here" marker in the same pass as the routes.
    if let Some(fix) = s.last_fix {
        append_gps_marker(&mut route_verts, s, fix);
    }
    let route_buf = if !route_verts.is_empty() {
        Some(s.renderer.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("route verts"),
            contents: cast_slice(&route_verts),
            usage: wgpu::BufferUsages::VERTEX,
        }))
    } else {
        None
    };

    // Build the overlay quad if the profile is currently shown. Vertex buffer
    // is allocated outside the render pass so it outlives the borrow.
    let overlay_buf = if s.profile_overlay.is_some() {
        let v = overlay_quad_vertices(s.view.viewport_w, s.view.viewport_h);
        Some(s.renderer.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("overlay quad"),
            contents: cast_slice(&v),
            usage: wgpu::BufferUsages::VERTEX,
        }))
    } else {
        None
    };

    let mut encoder = s
        .renderer
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame encoder") });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("tile pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view_tex,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.08, g: 0.08, b: 0.10, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        if let Some(buf) = &instance_buf {
            pass.set_pipeline(&s.renderer.pipeline);
            pass.set_bind_group(0, &s.renderer.view_bind_group, &[]);
            pass.set_vertex_buffer(0, s.renderer.quad_vertex_buf.slice(..));
            pass.set_vertex_buffer(1, buf.slice(..));
            for (i, bg) in bind_groups.iter().enumerate() {
                pass.set_bind_group(1, &**bg, &[]);
                pass.draw(0..6, (i as u32)..(i as u32 + 1));
            }
        }
        // Route overlay (red polyline + waypoint markers) drawn on top of tiles.
        if let Some(buf) = &route_buf {
            pass.set_pipeline(&s.renderer.route_pipeline);
            pass.set_vertex_buffer(0, buf.slice(..));
            pass.draw(0..route_verts.len() as u32, 0..1);
        }
        // Profile overlay (centred chart image) drawn on top of everything.
        if let (Some(buf), Some(bg)) = (&overlay_buf, &s.profile_overlay) {
            pass.set_pipeline(&s.renderer.overlay_pipeline);
            pass.set_bind_group(0, &**bg, &[]);
            pass.set_vertex_buffer(0, buf.slice(..));
            pass.draw(0..6, 0..1);
        }
    }
    s.renderer.queue.submit(std::iter::once(encoder.finish()));
    frame.present();

    if more_to_load {
        // Schedule another frame to continue progressive loading.
        s.window.request_redraw();
    }

    if s.last_status_at.elapsed().as_millis() > 250 {
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tiles = instances.len();
        let cached = s.cache.len();
        let total = candidates.len();
        eprint!(
            "\rzoom={:.4}  drawn={tiles}/{total}  cached={cached}  new={new_uploads}  frame={ms:.1}ms        ",
            s.view.zoom
        );
        s.last_status_at = Instant::now();
    }
}

fn main() {
    // Usage: qct-view <path.qct> [--at LAT,LON]
    let args: Vec<String> = std::env::args().collect();
    let path = if args.len() >= 2 {
        std::path::PathBuf::from(&args[1])
    } else {
        std::path::PathBuf::from(r"C:\maps\OS Landranger\OS Landranger - Area 12.qct")
    };
    let mut at: Option<(f64, f64)> = None;
    // GPS over NMEA/UDP. On by default — bind all interfaces so the fix arrives
    // whichever adapter the iPhone USB tether comes up on. GPS2IP's default
    // NMEA UDP port is 11123; override with --gps-port, disable with --no-gps.
    let mut gps_enabled = true;
    let mut gps_port: u16 = 11123;
    // When set, dial this device over TCP and read its NMEA stream (GPS2IP Lite
    // "Socket" mode, where the phone is the server). When unset, we instead bind
    // and listen for UDP pushes (GPS2IP full, custom apps).
    let mut gps_connect: Option<String> = None;
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--at" && i + 1 < args.len() {
            let s = &args[i + 1];
            let parts: Vec<&str> = s.split(',').collect();
            if parts.len() == 2 {
                if let (Ok(lat), Ok(lon)) = (parts[0].trim().parse::<f64>(), parts[1].trim().parse::<f64>()) {
                    at = Some((lat, lon));
                } else {
                    eprintln!("could not parse --at value {s:?}; expected LAT,LON");
                }
            } else {
                eprintln!("--at expects LAT,LON (got {s:?})");
            }
            i += 2;
        } else if args[i] == "--no-gps" {
            gps_enabled = false;
            i += 1;
        } else if args[i] == "--gps-connect" && i + 1 < args.len() {
            gps_connect = Some(args[i + 1].clone());
            i += 2;
        } else if args[i] == "--gps-port" && i + 1 < args.len() {
            match args[i + 1].parse::<u16>() {
                Ok(p) => gps_port = p,
                Err(_) => eprintln!("--gps-port expects a port number (got {:?})", args[i + 1]),
            }
            i += 2;
        } else {
            eprintln!("ignoring unknown arg {:?}", args[i]);
            i += 1;
        }
    }
    // Load the catalog so [ / ] can swap between sheets covering the same point.
    let catalog_path = std::path::PathBuf::from(r"C:\maps\catalog.json");
    let catalog = match catalog::Catalog::load_json(&catalog_path) {
        Ok(c) => {
            println!("loaded catalog: {} entries", c.entries.len());
            Some(c)
        }
        Err(e) => {
            eprintln!(
                "WARN: could not load {} ({e}); [/] detail switching disabled",
                catalog_path.display()
            );
            None
        }
    };

    let event_loop = EventLoop::<UserEvent>::with_user_event().build().expect("event loop");

    // Start the GPS listener before the window comes up so a fix that arrives
    // during init can centre the opening view. The UDP thread forwards each fix
    // into the winit loop via the proxy, which wakes `user_event`.
    if gps_enabled {
        if let Some(target) = gps_connect {
            // TCP client mode (GPS2IP Lite: phone is the server). Default the
            // port if the user gave a bare host.
            let target = if target.contains(':') { target } else { format!("{target}:{gps_port}") };
            let proxy = event_loop.create_proxy();
            match sensor::spawn_tcp_client(target.clone(), move |fix| {
                let _ = proxy.send_event(UserEvent::Gps(fix));
            }) {
                Ok(_) => println!(
                    "gps: connecting out to {target} (TCP/NMEA — GPS2IP Lite; G toggles follow, --no-gps to disable)"
                ),
                Err(e) => eprintln!("gps: could not start TCP client for {target}: {e}; GPS disabled"),
            }
        } else {
            let bind = format!("0.0.0.0:{gps_port}");
            let proxy = event_loop.create_proxy();
            match sensor::spawn_udp_listener(&bind, move |fix| {
                // Loop closed (app exiting) is the only error; nothing to do.
                let _ = proxy.send_event(UserEvent::Gps(fix));
            }) {
                Ok(_) => println!(
                    "gps: listening on {bind} for NMEA/UDP (point a UDP-push app here; G toggles follow, --no-gps to disable)"
                ),
                Err(e) => eprintln!("gps: could not bind {bind}: {e}; GPS disabled"),
            }
        }
    }

    let mut app = App::new(path, at, catalog);
    event_loop.run_app(&mut app).expect("run");
}
