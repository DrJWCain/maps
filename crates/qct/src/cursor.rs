//! Tiny byte-slice cursor with little-endian readers and bounds-checked seeking.
//! Used for parsing the QCT header.

use std::io;

pub struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn seek(&mut self, pos: usize) -> io::Result<()> {
        if pos > self.bytes.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "seek out of bounds"));
        }
        self.pos = pos;
        Ok(())
    }

    pub fn skip(&mut self, n: usize) -> io::Result<()> {
        self.seek(self.pos + n)
    }

    pub fn u8(&mut self) -> io::Result<u8> {
        if self.pos >= self.bytes.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "u8 past eof"));
        }
        let v = self.bytes[self.pos];
        self.pos += 1;
        Ok(v)
    }

    pub fn u32(&mut self) -> io::Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub fn f64(&mut self) -> io::Result<f64> {
        let bytes = self.take(8)?;
        Ok(f64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos + n > self.bytes.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "read past eof"));
        }
        let s = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    /// Read a NUL-terminated ASCII string at the given absolute offset.
    /// Returns the empty string if `offset` is 0 (null pointer) — this is the
    /// fix for fields like `scale`/`datum`/`projection` which are often unset
    /// and were previously decoded as the file's magic bytes.
    pub fn read_string_at(&self, offset: usize) -> String {
        if offset == 0 || offset >= self.bytes.len() {
            return String::new();
        }
        let mut end = offset;
        while end < self.bytes.len() && self.bytes[end] != 0 {
            end += 1;
        }
        // QCT strings are 8-bit ASCII but a few sheets contain Latin-1
        // characters (degree signs, etc.). Decode lossily.
        let slice = &self.bytes[offset..end];
        slice.iter().map(|&b| b as char).collect()
    }
}
