import {
  add,
  dot,
  identity,
  matAdd,
  matScale,
  matSub,
  matVec,
  norm,
  outer,
  round,
  scale,
  solveLinear,
  sub,
} from './math.js';

export const startPoint = [2.2, -1.6, 1.4];
export const startPoint2 = [2.2, -1.6];
export const startPoint1 = [2.2];
export const defaultExpression =
  '2.2*x*x + 1.7*y*y + 2.5*z*z + 0.8*x*y - 1.1*x*z + 0.9*y*z + 1.4*x - 2.1*y + 0.7*z + 0.35*exp(0.6*x - 0.4*y + 0.5*z) + 0.25*exp(-0.3*x + 0.7*y - 0.2*z)';
export const defaultExpression2 =
  '2.2*x*x + 1.7*y*y + 0.8*x*y + 1.4*x - 2.1*y + 0.35*exp(0.6*x - 0.4*y) + 0.25*exp(-0.3*x + 0.7*y)';
export const defaultExpression1 = '2.2*x*x + 1.4*x + 0.35*exp(0.6*x) + 0.25*exp(-0.3*x)';

export function objective([x, y, z]) {
  const q =
    2.2 * x ** 2 +
    1.7 * y ** 2 +
    2.5 * z ** 2 +
    0.8 * x * y -
    1.1 * x * z +
    0.9 * y * z +
    1.4 * x -
    2.1 * y +
    0.7 * z;

  const e1 = 0.35 * Math.exp(0.6 * x - 0.4 * y + 0.5 * z);
  const e2 = 0.25 * Math.exp(-0.3 * x + 0.7 * y - 0.2 * z);

  return q + e1 + e2;
}

export function compileObjective(expression) {
  const helpers = {
    abs: Math.abs,
    acos: Math.acos,
    asin: Math.asin,
    atan: Math.atan,
    cos: Math.cos,
    exp: Math.exp,
    log: Math.log,
    max: Math.max,
    min: Math.min,
    pow: Math.pow,
    sin: Math.sin,
    sqrt: Math.sqrt,
    tan: Math.tan,
  };
  const names = Object.keys(helpers);
  const values = Object.values(helpers);
  const evaluator = new Function('x', 'y', 'z', ...names, `"use strict"; return (${expression});`);

  return (point) => {
    const value = Number(evaluator(point[0], point[1], point[2] ?? 0, ...values));
    if (!Number.isFinite(value)) {
      throw new Error('Функция вернула нечисловое значение');
    }
    return value;
  };
}

export function numericalGradient(fn, point, step = 1e-5) {
  return point.map((_, axis) => {
    const plus = [...point];
    const minus = [...point];
    plus[axis] += step;
    minus[axis] -= step;
    return (fn(plus) - fn(minus)) / (2 * step);
  });
}

export function numericalHessian(fn, point, step = 1e-4) {
  return point.map((_, i) =>
    point.map((__, j) => {
      const pp = [...point];
      const pm = [...point];
      const mp = [...point];
      const mm = [...point];
      pp[i] += step;
      pp[j] += step;
      pm[i] += step;
      pm[j] -= step;
      mp[i] -= step;
      mp[j] += step;
      mm[i] -= step;
      mm[j] -= step;
      return (fn(pp) - fn(pm) - fn(mp) + fn(mm)) / (4 * step * step);
    }),
  );
}

export function createProblem({ expression = defaultExpression, start = startPoint, dimension = start.length } = {}) {
  const fn = compileObjective(expression);
  return {
    expression,
    dimension,
    start: [...start],
    objective: fn,
    gradient: (point) => numericalGradient(fn, point),
    hessian: (point) => numericalHessian(fn, point),
  };
}

export function gradient([x, y, z]) {
  const e1 = Math.exp(0.6 * x - 0.4 * y + 0.5 * z);
  const e2 = Math.exp(-0.3 * x + 0.7 * y - 0.2 * z);

  return [
    4.4 * x + 0.8 * y - 1.1 * z + 1.4 + 0.21 * e1 - 0.075 * e2,
    3.4 * y + 0.8 * x + 0.9 * z - 2.1 - 0.14 * e1 + 0.175 * e2,
    5.0 * z - 1.1 * x + 0.9 * y + 0.7 + 0.175 * e1 - 0.05 * e2,
  ];
}

export function hessian([x, y, z]) {
  const e1 = Math.exp(0.6 * x - 0.4 * y + 0.5 * z);
  const e2 = Math.exp(-0.3 * x + 0.7 * y - 0.2 * z);
  const a = [0.6, -0.4, 0.5];
  const b = [-0.3, 0.7, -0.2];
  const base = [
    [4.4, 0.8, -1.1],
    [0.8, 3.4, 0.9],
    [-1.1, 0.9, 5.0],
  ];

  return matAdd(matAdd(base, matScale(outer(a, a), 0.35 * e1)), matScale(outer(b, b), 0.25 * e2));
}

function makePoint(problem, iteration, point, alpha, label, extra = {}) {
  const grad = problem.gradient(point);
  return {
    iteration,
    point,
    x: point[0],
    y: point[1],
    z: point[2] ?? 0,
    f: problem.objective(point),
    gradNorm: norm(grad),
    alpha,
    label,
    ...extra,
  };
}

function armijo(problem, point, direction, initialStep = 1, beta = 0.5, sigma = 1e-4) {
  const g = problem.gradient(point);
  const f0 = problem.objective(point);
  let alpha = initialStep;
  const directional = dot(g, direction);

  for (let tries = 0; tries < 40; tries += 1) {
    const candidate = add(point, scale(direction, alpha));
    if (problem.objective(candidate) <= f0 + sigma * alpha * directional) {
      return { alpha, point: candidate, splits: tries };
    }
    alpha *= beta;
  }

  return { alpha, point: add(point, scale(direction, alpha)), splits: 40 };
}

function withConvergence(history, optimumValue) {
  return history.map((item, index) => {
    const previousError = index === 0 ? null : Math.abs(history[index - 1].f - optimumValue);
    const error = Math.abs(item.f - optimumValue);
    const q = previousError && previousError > 1e-12 ? error / previousError : null;
    return {
      ...item,
      error,
      q,
    };
  });
}

export function gradientDescent(options = {}) {
  const problem = options.problem ?? createProblem();
  const maxIterations = options.maxIterations ?? 80;
  const tolerance = options.tolerance ?? 1e-6;
  let point = [...(options.start ?? problem.start)];
  const history = [makePoint(problem, 0, point, null, 'Старт')];

  for (let iteration = 1; iteration <= maxIterations; iteration += 1) {
    const g = problem.gradient(point);
    if (norm(g) < tolerance) break;

    const direction = scale(g, -1);
    const step = armijo(problem, point, direction, 1);
    point = step.point;
    history.push(makePoint(problem, iteration, point, step.alpha, 'Градиентный метод', { splits: step.splits }));

    if (norm(problem.gradient(point)) < tolerance) break;
  }

  return history;
}

function exploratorySearch(problem, point, delta) {
  let base = [...point];
  let best = problem.objective(base);

  for (let axis = 0; axis < point.length; axis += 1) {
    const positive = [...base];
    positive[axis] += delta;
    const positiveValue = problem.objective(positive);

    if (positiveValue < best) {
      base = positive;
      best = positiveValue;
      continue;
    }

    const negative = [...base];
    negative[axis] -= delta;
    const negativeValue = problem.objective(negative);

    if (negativeValue < best) {
      base = negative;
      best = negativeValue;
    }
  }

  return base;
}

export function hookeJeeves(options = {}) {
  const problem = options.problem ?? createProblem();
  const maxIterations = options.maxIterations ?? 100;
  const tolerance = options.tolerance ?? 1e-6;
  let delta = options.delta ?? 0.8;
  let point = [...(options.start ?? problem.start)];
  const history = [makePoint(problem, 0, point, null, 'Старт', { delta })];

  for (let iteration = 1; iteration <= maxIterations && delta > tolerance; iteration += 1) {
    const explored = exploratorySearch(problem, point, delta);

    if (problem.objective(explored) < problem.objective(point)) {
      const pattern = add(explored, sub(explored, point));
      const next = problem.objective(pattern) < problem.objective(explored) ? pattern : explored;
      point = next;
      history.push(makePoint(problem, iteration, point, delta, 'Хук-Дживс', { delta }));
    } else {
      delta *= 0.5;
      history.push(makePoint(problem, iteration, point, delta, 'Дробление delta', { delta }));
    }

    if (norm(problem.gradient(point)) < tolerance && delta < 1e-4) break;
  }

  return history;
}

export function newtonMethod(options = {}) {
  const problem = options.problem ?? createProblem();
  const maxIterations = options.maxIterations ?? 40;
  const tolerance = options.tolerance ?? 1e-8;
  let point = [...(options.start ?? problem.start)];
  const history = [makePoint(problem, 0, point, null, 'Старт')];

  for (let iteration = 1; iteration <= maxIterations; iteration += 1) {
    const g = problem.gradient(point);
    if (norm(g) < tolerance) break;

    const direction = solveLinear(problem.hessian(point), scale(g, -1)) ?? scale(g, -1);
    const step = armijo(problem, point, direction, 1);
    point = step.point;
    history.push(makePoint(problem, iteration, point, step.alpha, 'Метод Ньютона', { splits: step.splits }));

    if (norm(problem.gradient(point)) < tolerance) break;
  }

  return history;
}

export function dfpMethod(options = {}) {
  const problem = options.problem ?? createProblem();
  const maxIterations = options.maxIterations ?? 70;
  const tolerance = options.tolerance ?? 1e-7;
  let point = [...(options.start ?? problem.start)];
  let inverseHessian = identity(point.length);
  const history = [makePoint(problem, 0, point, null, 'Старт')];

  for (let iteration = 1; iteration <= maxIterations; iteration += 1) {
    const g = problem.gradient(point);
    if (norm(g) < tolerance) break;

    let direction = scale(matVec(inverseHessian, g), -1);
    if (dot(direction, g) >= 0) {
      inverseHessian = identity(point.length);
      direction = scale(g, -1);
    }

    const step = armijo(problem, point, direction, 1);
    const nextPoint = step.point;
    const s = sub(nextPoint, point);
    const y = sub(problem.gradient(nextPoint), g);
    const sy = dot(s, y);
    const hy = matVec(inverseHessian, y);
    const yhy = dot(y, hy);

    if (Math.abs(sy) > 1e-12 && Math.abs(yhy) > 1e-12) {
      const first = matScale(outer(s, s), 1 / sy);
      const second = matScale(outer(hy, hy), 1 / yhy);
      inverseHessian = matAdd(matSub(inverseHessian, second), first);
    } else {
      inverseHessian = identity(point.length);
    }

    point = nextPoint;
    history.push(makePoint(problem, iteration, point, step.alpha, 'DFP', { splits: step.splits }));

    if (norm(problem.gradient(point)) < tolerance) break;
  }

  return history;
}

export function solveAll(problem = createProblem()) {
  const raw = {
    gradient: gradientDescent({ problem }),
    hooke: hookeJeeves({ problem }),
    newton: newtonMethod({ problem }),
    dfp: dfpMethod({ problem }),
  };
  const optimumValue = Math.min(...Object.values(raw).map((history) => history.at(-1).f));

  return Object.fromEntries(
    Object.entries(raw).map(([key, history]) => [key, withConvergence(history, optimumValue)]),
  );
}

export function formatPoint(point) {
  return `(${point.map((value) => round(value, 4)).join('; ')})`;
}

export const methodMeta = {
  gradient: {
    title: 'Градиентный метод',
    short: '1 порядок',
    color: '#2563eb',
  },
  hooke: {
    title: 'Хук-Дживс',
    short: 'комбинация',
    color: '#d97706',
  },
  newton: {
    title: 'Метод Ньютона',
    short: '2 порядок',
    color: '#059669',
  },
  dfp: {
    title: 'Дэвидон-Флетчер-Пауэлл',
    short: 'DFP',
    color: '#dc2626',
  },
};
