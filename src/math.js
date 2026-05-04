const EPS = 1e-10;

export const dot = (a, b) => a.reduce((sum, value, index) => sum + value * b[index], 0);
export const norm = (v) => Math.sqrt(dot(v, v));
export const add = (a, b) => a.map((value, index) => value + b[index]);
export const sub = (a, b) => a.map((value, index) => value - b[index]);
export const scale = (v, factor) => v.map((value) => value * factor);

export function matVec(matrix, vector) {
  return matrix.map((row) => dot(row, vector));
}

export function identity(size) {
  return Array.from({ length: size }, (_, row) =>
    Array.from({ length: size }, (_, col) => (row === col ? 1 : 0)),
  );
}

export function outer(a, b) {
  return a.map((av) => b.map((bv) => av * bv));
}

export function matAdd(a, b) {
  return a.map((row, i) => row.map((value, j) => value + b[i][j]));
}

export function matSub(a, b) {
  return a.map((row, i) => row.map((value, j) => value - b[i][j]));
}

export function matScale(matrix, factor) {
  return matrix.map((row) => row.map((value) => value * factor));
}

export function solveLinear(matrix, rhs) {
  const size = rhs.length;
  const a = matrix.map((row, i) => [...row, rhs[i]]);

  for (let col = 0; col < size; col += 1) {
    let pivot = col;
    for (let row = col + 1; row < size; row += 1) {
      if (Math.abs(a[row][col]) > Math.abs(a[pivot][col])) pivot = row;
    }

    if (Math.abs(a[pivot][col]) < EPS) {
      return null;
    }

    [a[col], a[pivot]] = [a[pivot], a[col]];
    const divisor = a[col][col];
    for (let j = col; j <= size; j += 1) a[col][j] /= divisor;

    for (let row = 0; row < size; row += 1) {
      if (row === col) continue;
      const factor = a[row][col];
      for (let j = col; j <= size; j += 1) {
        a[row][j] -= factor * a[col][j];
      }
    }
  }

  return a.map((row) => row[size]);
}

export function solveLinear3(matrix, rhs) {
  return solveLinear(matrix, rhs);
}

export function round(value, digits = 6) {
  if (!Number.isFinite(value)) return value;
  return Number(value.toFixed(digits));
}
