//! Phone sensor ingest. Receives NMEA-0183 position sentences over UDP (as
//! streamed by GPS2IP and similar iOS apps over a USB-C tether) and turns them
//! into [`Fix`] values.
//!
//! Deliberately knows nothing about maps, pixels, or wgpu — the viewer converts
//! a `Fix`'s WGS-84 lat/lon into map pixels itself. That keeps this crate a
//! drop-in for the eventual custom AirHorizon packet format: only the parser
//! changes, the listener and `Fix` stay put.

use std::io::{self, BufRead, BufReader};
use std::net::{TcpStream, UdpSocket};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// A single position fix decoded from a GNSS sentence. Lat/lon are WGS-84
/// degrees, positive north/east. The optional fields are present only when the
/// originating sentence carried them (GGA has altitude/sats/quality; RMC does
/// not).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fix {
    pub lat: f64,
    pub lon: f64,
    /// Altitude above mean sea level in metres (GGA only).
    pub alt_m: Option<f64>,
    /// Satellites used in the solution (GGA only).
    pub sats: Option<u8>,
    /// GGA fix quality: 0 = invalid, 1 = GPS, 2 = DGPS, … (GGA only).
    pub quality: Option<u8>,
}

/// Parse one NMEA sentence line into a [`Fix`]. Returns `None` for sentences
/// that aren't a positional GGA/RMC, that fail their checksum, or that carry no
/// usable position (e.g. an RMC with a "void" status, or empty lat/lon fields).
///
/// Accepts any talker ID — `$GP…`, `$GN…`, `$GL…`, `$GA…` — by matching only
/// the three-letter sentence type.
pub fn parse_nmea_line(line: &str) -> Option<Fix> {
    let line = line.trim();
    if !line.starts_with('$') {
        return None;
    }
    // Split off the "*HH" checksum suffix if present.
    let (body, checksum) = match line.split_once('*') {
        Some((b, c)) => (b, Some(c)),
        None => (line, None),
    };
    // Validate the checksum when we can read one; a genuine mismatch drops the
    // sentence, but a malformed/short checksum field is tolerated.
    if let Some(cs) = checksum {
        if let Some(hex) = cs.get(0..2) {
            if let Ok(expected) = u8::from_str_radix(hex, 16) {
                // XOR of every byte between '$' and '*', exclusive.
                let actual = body.bytes().skip(1).fold(0u8, |a, b| a ^ b);
                if actual != expected {
                    return None;
                }
            }
        }
    }

    let fields: Vec<&str> = body.split(',').collect();
    let tag = fields.first()?;
    if tag.len() < 6 {
        return None;
    }
    match &tag[tag.len() - 3..] {
        "GGA" => parse_gga(&fields),
        "RMC" => parse_rmc(&fields),
        _ => None,
    }
}

/// GGA: `$xxGGA,utc,lat,N/S,lon,E/W,quality,sats,hdop,alt,M,…`
fn parse_gga(f: &[&str]) -> Option<Fix> {
    let lat = parse_coord(f.get(2)?, f.get(3)?)?;
    let lon = parse_coord(f.get(4)?, f.get(5)?)?;
    // Quality 0 means "no fix" — reject so we never centre on a null island.
    let quality = f.get(6).and_then(|s| s.parse::<u8>().ok());
    if quality == Some(0) {
        return None;
    }
    Some(Fix {
        lat,
        lon,
        alt_m: f.get(9).and_then(|s| s.parse::<f64>().ok()),
        sats: f.get(7).and_then(|s| s.parse::<u8>().ok()),
        quality,
    })
}

/// RMC: `$xxRMC,utc,status,lat,N/S,lon,E/W,speed,course,date,…`
fn parse_rmc(f: &[&str]) -> Option<Fix> {
    // Status 'A' = valid, 'V' = navigation receiver warning (void).
    if *f.get(2)? != "A" {
        return None;
    }
    let lat = parse_coord(f.get(3)?, f.get(4)?)?;
    let lon = parse_coord(f.get(5)?, f.get(6)?)?;
    Some(Fix { lat, lon, alt_m: None, sats: None, quality: None })
}

/// Parse an NMEA `ddmm.mmmm` / `dddmm.mmmm` coordinate plus its hemisphere
/// letter into signed decimal degrees. The degree field is everything before
/// the final two integer (whole-minute) digits, so this handles both the
/// 2-digit-degree latitude and 3-digit-degree longitude forms.
fn parse_coord(value: &str, hemi: &str) -> Option<f64> {
    if value.is_empty() {
        return None;
    }
    let dot = value.find('.')?;
    let deg_end = dot.checked_sub(2)?; // minutes are the 2 digits before the dot
    let deg: f64 = value.get(..deg_end)?.parse().ok()?;
    let min: f64 = value.get(deg_end..)?.parse().ok()?;
    let mut decimal = deg + min / 60.0;
    if matches!(hemi, "S" | "W") {
        decimal = -decimal;
    }
    Some(decimal)
}

/// Bind a UDP socket and stream parsed fixes to `on_fix` on a background
/// thread. One datagram may contain several newline-separated sentences; each
/// is parsed independently. Returns the thread handle (the listener runs until
/// the process exits).
///
/// `bind` is a standard socket address such as `"0.0.0.0:11123"` — bind to all
/// interfaces so the fix arrives whichever adapter the USB tether comes up on.
pub fn spawn_udp_listener<F>(bind: &str, mut on_fix: F) -> io::Result<JoinHandle<()>>
where
    F: FnMut(Fix) + Send + 'static,
{
    let socket = UdpSocket::bind(bind)?;
    thread::Builder::new().name("gps-udp".into()).spawn(move || {
        let mut buf = [0u8; 4096];
        loop {
            match socket.recv_from(&mut buf) {
                Ok((n, _src)) => {
                    let Ok(text) = std::str::from_utf8(&buf[..n]) else { continue };
                    for line in text.split(['\r', '\n']) {
                        if let Some(fix) = parse_nmea_line(line) {
                            on_fix(fix);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("gps: recv error: {e}");
                    // Avoid a hot spin if the socket enters a persistent error.
                    thread::sleep(Duration::from_millis(200));
                }
            }
        }
    })
}

/// Connect *out* to a device that streams NMEA over a TCP socket and forward
/// parsed fixes to `on_fix`. This is the topology GPS2IP **Lite** uses: the
/// phone is the server (listening on its own IP, default port 11123) and we are
/// the client.
///
/// `addr` is `"host:port"`, e.g. `"192.168.1.42:11123"`. The thread reconnects
/// forever — if the phone isn't ready yet, the link drops, or the app is
/// backgrounded, it retries every couple of seconds — so it's safe to start
/// before the phone is streaming. Returns the thread handle.
pub fn spawn_tcp_client<F>(addr: String, mut on_fix: F) -> io::Result<JoinHandle<()>>
where
    F: FnMut(Fix) + Send + 'static,
{
    thread::Builder::new().name("gps-tcp".into()).spawn(move || loop {
        match TcpStream::connect(&addr) {
            Ok(stream) => {
                println!("gps: connected to {addr}");
                // NMEA is line-oriented; BufReader::lines splits on \n and
                // trims the trailing \r, so each item is one sentence.
                for line in BufReader::new(stream).lines() {
                    match line {
                        Ok(l) => {
                            if let Some(fix) = parse_nmea_line(&l) {
                                on_fix(fix);
                            }
                        }
                        Err(e) => {
                            eprintln!("gps: read error: {e}");
                            break;
                        }
                    }
                }
                eprintln!("gps: connection to {addr} closed; reconnecting");
            }
            Err(e) => eprintln!("gps: connect {addr} failed: {e}; retrying in 2s"),
        }
        thread::sleep(Duration::from_secs(2));
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-4, "{a} != {b}");
    }

    #[test]
    fn gga_parses_position_and_altitude() {
        let f = parse_nmea_line(
            "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*47",
        )
        .expect("valid GGA");
        approx(f.lat, 48.1173);
        approx(f.lon, 11.51667);
        approx(f.alt_m.unwrap(), 545.4);
        assert_eq!(f.sats, Some(8));
        assert_eq!(f.quality, Some(1));
    }

    #[test]
    fn rmc_parses_position() {
        let f = parse_nmea_line(
            "$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A",
        )
        .expect("valid RMC");
        approx(f.lat, 48.1173);
        approx(f.lon, 11.51667);
        assert_eq!(f.alt_m, None);
    }

    #[test]
    fn southern_western_hemispheres_are_negative() {
        // Checksum-free form (the parser tolerates a missing "*HH"), so the
        // test stays readable without hand-computing an XOR. S/W must negate.
        let f = parse_nmea_line("$GNGGA,101112,5430.000,S,00300.000,W,1,06,1.2,800.0,M,,M,,")
            .expect("GGA without checksum parses");
        approx(f.lat, -54.5);
        approx(f.lon, -3.0);
    }

    #[test]
    fn bad_checksum_is_rejected() {
        // Same as the valid GGA but with a wrong checksum byte.
        assert!(parse_nmea_line(
            "$GPGGA,123519,4807.038,N,01131.000,E,1,08,0.9,545.4,M,46.9,M,,*00"
        )
        .is_none());
    }

    #[test]
    fn void_rmc_and_no_fix_gga_are_rejected() {
        assert!(parse_nmea_line("$GPRMC,123519,V,4807.038,N,01131.000,E,,,230394,,*XX").is_none());
        assert!(parse_nmea_line("$GPGGA,123519,4807.038,N,01131.000,E,0,00,,,M,,M,,").is_none());
    }

    #[test]
    fn non_position_sentences_ignored() {
        assert!(parse_nmea_line("$GPGSV,3,1,11,03,03,111,00").is_none());
        assert!(parse_nmea_line("garbage").is_none());
        assert!(parse_nmea_line("").is_none());
    }
}
