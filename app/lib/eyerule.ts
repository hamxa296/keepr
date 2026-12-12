// The closed-eye rule (D45). Two readings of the same MediaPipe FaceLandmarker mesh must agree before a
// face is flagged: the eye aspect ratio (EAR, geometry of 6 lid landmarks) and the eyeBlink blendshape
// (the landmarker's own blink score). Both thresholds were fit on CEW closed vs CelebA open faces in D20
// (results/face_labels/face_labels.csv.report.txt); neither was tuned on the hand-labelled check set.
// On the 194 hand-labelled Phototriage faces, asking for both keeps every closed eye the EAR rule
// caught (20 of 30) and drops 10 of its 36 false flags (balanced accuracy 0.724 -> 0.754): a smile
// narrows the lids and lowers EAR, and the blink score disagrees on some of those faces.
export const EAR_OPEN = 0.204;
/** eyeBlink (mean of left and right) at or above this reads as closed; D20 fit "1 - blink >= 0.7128" as open */
export const BLINK_CLOSED = 0.2872;

/** blink is null when the landmarker gave no blendshapes; the EAR rule then decides alone. */
export function eyesShut(earMean: number, blink: number | null): boolean {
  if (earMean >= EAR_OPEN) return false;
  return blink === null || Number.isNaN(blink) || blink >= BLINK_CLOSED;
}
