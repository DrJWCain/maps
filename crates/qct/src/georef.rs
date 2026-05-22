//! Forward and inverse georeferencing polynomials (spec sections 6.3 & 8.0).
//!
//! Layout of the 40 coefficients in file order:
//!   0..10  eas terms: (const, Y, X, YY, XY, XX, YYY, YYX, YXX, XXX)
//!   10..20 nor terms: same order
//!   20..30 lat terms: (const, X, Y, XX, XY, YY, XXX, XXY, XYY, YYY)
//!   30..40 lon terms: same order
//!
//! Note: the eas/nor side names variables Y=latitude, X=longitude;
//! the lat/lon side names variables X=image-x, Y=image-y. Confusing but the
//! file ordering reflects it.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatLon {
    pub lat: f64,
    pub lon: f64,
}

#[derive(Debug, Clone)]
pub struct Georef {
    eas: [f64; 10],
    nor: [f64; 10],
    lat: [f64; 10],
    lon: [f64; 10],
    pub datum_shift_north: f64,
    pub datum_shift_east: f64,
}

impl Georef {
    pub fn from_raw(coeffs: [f64; 40], datum_shift_north: f64, datum_shift_east: f64) -> Self {
        let mut eas = [0.0; 10];
        let mut nor = [0.0; 10];
        let mut lat = [0.0; 10];
        let mut lon = [0.0; 10];
        eas.copy_from_slice(&coeffs[0..10]);
        nor.copy_from_slice(&coeffs[10..20]);
        lat.copy_from_slice(&coeffs[20..30]);
        lon.copy_from_slice(&coeffs[30..40]);
        Self {
            eas,
            nor,
            lat,
            lon,
            datum_shift_north,
            datum_shift_east,
        }
    }

    /// Pixel (x, y) -> WGS-84 (lat, lon).
    pub fn pixel_to_latlon(&self, x: f64, y: f64) -> LatLon {
        let lat = eval_xy(&self.lat, x, y) + self.datum_shift_north;
        let lon = eval_xy(&self.lon, x, y) + self.datum_shift_east;
        LatLon { lat, lon }
    }

    /// WGS-84 (lat, lon) -> pixel (x, y).
    pub fn latlon_to_pixel(&self, ll: LatLon) -> (f64, f64) {
        // Subtract the datum shift before feeding to the inverse polynomial.
        let phi = ll.lat - self.datum_shift_north;
        let lam = ll.lon - self.datum_shift_east;
        // eas/nor coefficients are laid out as (const, Y=phi, X=lam, YY, XY, XX, YYY, YYX, YXX, XXX)
        let x = eval_phi_lam(&self.eas, phi, lam);
        let y = eval_phi_lam(&self.nor, phi, lam);
        (x, y)
    }
}

/// Forward polynomial: layout (const, X, Y, XX, XY, YY, XXX, XXY, XYY, YYY).
fn eval_xy(c: &[f64; 10], x: f64, y: f64) -> f64 {
    let xx = x * x;
    let yy = y * y;
    c[0]
        + c[1] * x
        + c[2] * y
        + c[3] * xx
        + c[4] * x * y
        + c[5] * yy
        + c[6] * xx * x
        + c[7] * xx * y
        + c[8] * x * yy
        + c[9] * yy * y
}

/// Inverse polynomial for eas/nor:
/// layout (const, Y=phi, X=lam, YY, XY, XX, YYY, YYX, YXX, XXX)
/// where X is longitude (lam), Y is latitude (phi).
fn eval_phi_lam(c: &[f64; 10], phi: f64, lam: f64) -> f64 {
    let phi2 = phi * phi;
    let lam2 = lam * lam;
    c[0]
        + c[1] * phi
        + c[2] * lam
        + c[3] * phi2
        + c[4] * lam * phi
        + c[5] * lam2
        + c[6] * phi2 * phi
        + c[7] * phi2 * lam
        + c[8] * phi * lam2
        + c[9] * lam2 * lam
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a georef whose forward map is the identity y=lat, x=lon
    /// (ignoring everything but the linear terms) and verify the inverse
    /// recovers the input.
    #[test]
    fn linear_identity_roundtrip() {
        // lat = y, lon = x  (linear, no constants, no datum shift)
        let mut raw = [0.0; 40];
        // lat[1] is X coefficient -> 0 (we want lat = y not x), lat[2] = Y coefficient -> 1
        raw[20 + 1] = 0.0;
        raw[20 + 2] = 1.0;
        // lon[1] = X coefficient -> 1 (we want lon = x), lon[2] = Y coefficient -> 0
        raw[30 + 1] = 1.0;
        raw[30 + 2] = 0.0;
        // For inverse: x = lon, y = lat
        // eas: const + easY*phi + easX*lam + ... ; we want x=lam, so easX=1
        raw[2] = 1.0; // eas[2] = X coefficient = lam
        // nor: y = phi, so norY=1
        raw[10 + 1] = 1.0; // nor[1] = Y coefficient = phi

        let g = Georef::from_raw(raw, 0.0, 0.0);
        let ll = g.pixel_to_latlon(123.0, 456.0);
        assert!((ll.lat - 456.0).abs() < 1e-9, "lat: {}", ll.lat);
        assert!((ll.lon - 123.0).abs() < 1e-9, "lon: {}", ll.lon);
        let (x, y) = g.latlon_to_pixel(ll);
        assert!((x - 123.0).abs() < 1e-9, "x: {}", x);
        assert!((y - 456.0).abs() < 1e-9, "y: {}", y);
    }

    #[test]
    fn datum_shift_applied() {
        let raw = [0.0; 40];
        let mut g = Georef::from_raw(raw, 0.0, 0.0);
        g.datum_shift_north = 0.5;
        g.datum_shift_east = -0.25;
        let ll = g.pixel_to_latlon(0.0, 0.0);
        assert!((ll.lat - 0.5).abs() < 1e-9);
        assert!((ll.lon - (-0.25)).abs() < 1e-9);
    }
}
