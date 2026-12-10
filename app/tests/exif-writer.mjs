// Test helper: puts a minimal EXIF block (Make, Model, DateTimeOriginal) into a JPEG, so the e2e check
// can give the sample photos shot times without committing extra images.
export function withExif(jpeg, { make = "Keepr", model = "Test", time }) {
  const strs = [make + "\0", model + "\0", time + "\0"].map((s) => Buffer.from(s, "latin1"));
  const ifd0 = 8, exifIfd = ifd0 + 2 + 3 * 12 + 4, data = exifIfd + 2 + 12 + 4;
  const offs = [data, data + strs[0].length, data + strs[0].length + strs[1].length];
  const tiff = Buffer.alloc(offs[2] + strs[2].length);
  tiff.write("II", 0, "latin1");
  tiff.writeUInt16LE(42, 2);
  tiff.writeUInt32LE(ifd0, 4);
  const entry = (at, tag, type, count, value) => {
    tiff.writeUInt16LE(tag, at);
    tiff.writeUInt16LE(type, at + 2);
    tiff.writeUInt32LE(count, at + 4);
    tiff.writeUInt32LE(value, at + 8);
  };
  tiff.writeUInt16LE(3, ifd0);
  entry(ifd0 + 2, 0x010f, 2, strs[0].length, offs[0]);
  entry(ifd0 + 14, 0x0110, 2, strs[1].length, offs[1]);
  entry(ifd0 + 26, 0x8769, 4, 1, exifIfd);
  tiff.writeUInt32LE(0, ifd0 + 38);
  tiff.writeUInt16LE(1, exifIfd);
  entry(exifIfd + 2, 0x9003, 2, strs[2].length, offs[2]);
  tiff.writeUInt32LE(0, exifIfd + 14);
  strs.forEach((s, k) => s.copy(tiff, offs[k]));
  const body = Buffer.concat([Buffer.from("Exif\0\0", "latin1"), tiff]);
  const head = Buffer.from([0xff, 0xe1, (body.length + 2) >> 8, (body.length + 2) & 0xff]);
  return Buffer.concat([jpeg.subarray(0, 2), head, body, jpeg.subarray(2)]);
}

/** "2026:12:05 10:00:07" for a number of seconds after a base time */
export function exifTime(base, plusS) {
  return new Date(Date.parse(base) + plusS * 1000).toISOString().slice(0, 19).replace(/-/g, ":").replace("T", " ");
}
