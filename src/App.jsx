import { useEffect, useRef, useState } from 'react';
import Plotly from 'plotly.js-dist-min';
import {
  BarChart3,
  Check,
  FastForward,
  Pause,
  Play,
  RotateCcw,
  SkipForward,
  Target,
} from 'lucide-react';
import {
  createProblem,
  defaultExpression,
  defaultExpression1,
  defaultExpression2,
  formatPoint,
  methodMeta,
  solveAll,
  startPoint,
  startPoint1,
  startPoint2,
} from './optimization.js';
import { round } from './math.js';

const methods = Object.keys(methodMeta);
const plotConfig = {
  responsive: true,
  displaylogo: false,
  modeBarButtonsToRemove: ['lasso2d', 'select2d'],
};

function PlotView({ data, layout, config, className }) {
  const plotRef = useRef(null);

  useEffect(() => {
    if (!plotRef.current) return undefined;
    Plotly.react(plotRef.current, data, layout, config);

    return () => {
      if (plotRef.current) Plotly.purge(plotRef.current);
    };
  }, [config, data, layout]);

  return <div className={className} ref={plotRef} />;
}

function parseStartPoint(value, dimension) {
  const parts = value
    .split(/[;,\s]+/)
    .map((part) => part.trim())
    .filter(Boolean)
    .map(Number);

  if (parts.length !== dimension || parts.some((part) => !Number.isFinite(part))) {
    throw new Error(`Начальная точка должна содержать ${dimension} числа`);
  }

  return parts;
}

function buildSolution(expression, start, dimension) {
  const problem = createProblem({ expression, start, dimension });
  problem.objective(start);
  return {
    expression,
    start,
    dimension,
    problem,
    histories: solveAll(problem),
  };
}

function DimensionSwitch({ dimension, onChange }) {
  return (
    <div className="segmented-control" aria-label="Количество переменных">
      <button className={dimension === 1 ? 'active' : ''} onClick={() => onChange(1)} type="button">
        1 переменная
      </button>
      <button className={dimension === 2 ? 'active' : ''} onClick={() => onChange(2)} type="button">
        2 переменные
      </button>
      <button className={dimension === 3 ? 'active' : ''} onClick={() => onChange(3)} type="button">
        3 переменные
      </button>
    </div>
  );
}

function FunctionFormula({
  dimension,
  onDimensionChange,
  expression,
  setExpression,
  startText,
  setStartText,
  onApply,
  formError,
  activeStart,
}) {
  return (
    <section className="formula-band">
      <div className="formula-editor">
        <h1>Методы безусловной оптимизации</h1>
        <DimensionSwitch dimension={dimension} onChange={onDimensionChange} />
        <label>
          {dimension === 1 ? 'f(x)' : dimension === 2 ? 'f(x,y)' : 'f(x,y,z)'}
          <textarea value={expression} onChange={(event) => setExpression(event.target.value)} spellCheck="false" />
        </label>
      </div>
      <div className="start-box">
        <label>
          Начальная точка
          <input value={startText} onChange={(event) => setStartText(event.target.value)} />
        </label>
        <strong>{formatPoint(activeStart)}</strong>
        {formError && <span className="error-text">{formError}</span>}
        <button className="icon-button primary" onClick={onApply} type="button" title="Пересчитать задачу">
          <Check size={18} />
          <span>Поставить</span>
        </button>
      </div>
    </section>
  );
}

function Metric({ label, value }) {
  return (
    <div className="metric">
      <div className="metric-label">{label}</div>
      <strong>{value}</strong>
    </div>
  );
}

function MethodTabs({ activeMethod, onChange }) {
  return (
    <div className="method-tabs" role="tablist" aria-label="Методы">
      {methods.map((method) => (
        <button
          key={method}
          className={method === activeMethod ? 'active' : ''}
          onClick={() => onChange(method)}
          type="button"
          style={{ '--accent': methodMeta[method].color }}
        >
          <span>{methodMeta[method].title}</span>
          <small>{methodMeta[method].short}</small>
        </button>
      ))}
    </div>
  );
}

function makeRange(values, padding = 0.7) {
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(max - min, 1);
  return [min - span * padding, max + span * padding];
}

function linspace(min, max, count) {
  return Array.from({ length: count }, (_, index) => min + ((max - min) * index) / (count - 1));
}

function buildSurfaceGrid(problem, history, dimension, fixedZ, count = 46) {
  const xRange = makeRange(history.map((item) => item.x));
  const yRange = makeRange(history.map((item) => item.y));
  const x = linspace(xRange[0], xRange[1], count);
  const y = linspace(yRange[0], yRange[1], count);
  const z = y.map((yy) => x.map((xx) => problem.objective(dimension === 2 ? [xx, yy] : [xx, yy, fixedZ])));

  return { x, y, z };
}

function buildCurveGrid(problem, history, count = 160) {
  const xRange = makeRange(history.map((item) => item.x), 0.9);
  const x = linspace(xRange[0], xRange[1], count);
  const y = x.map((xx) => problem.objective([xx]));
  return { x, y };
}

function TrajectoryPlot({ dimension, problem, history, visibleHistory, meta }) {
  if (dimension === 1) {
    const grid = buildCurveGrid(problem, history);

    return (
      <PlotView
        className="plot"
        data={[
          {
            type: 'scatter',
            mode: 'lines',
            x: grid.x,
            y: grid.y,
            line: { color: '#64748b', width: 3 },
            hovertemplate: 'x=%{x:.4f}<br>f=%{y:.6f}<extra></extra>',
          },
          {
            type: 'scatter',
            mode: 'lines+markers',
            x: visibleHistory.map((item) => item.x),
            y: visibleHistory.map((item) => item.f),
            line: { color: meta.color, width: 3 },
            marker: { color: meta.color, size: 9, line: { color: '#111827', width: 1 } },
            text: visibleHistory.map((item) => `k=${item.iteration}`),
            hovertemplate: '%{text}<br>x=%{x:.4f}<br>f=%{y:.6f}<extra></extra>',
          },
        ]}
        layout={{
          autosize: true,
          margin: { l: 52, r: 14, t: 8, b: 42 },
          paper_bgcolor: 'rgba(0,0,0,0)',
          plot_bgcolor: '#fbfaf6',
          xaxis: { title: { text: 'x' }, gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          yaxis: { title: { text: 'f(x)' }, gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          showlegend: false,
        }}
        config={plotConfig}
      />
    );
  }

  if (dimension === 2) {
    const grid = buildSurfaceGrid(problem, history, 2, 0, 58);

    return (
      <PlotView
        className="plot"
        data={[
          {
            type: 'contour',
            x: grid.x,
            y: grid.y,
            z: grid.z,
            colorscale: 'YlGnBu',
            contours: { coloring: 'heatmap', showlabels: true },
            opacity: 0.86,
            showscale: true,
            colorbar: { title: { text: 'f' } },
            hovertemplate: 'x=%{x:.4f}<br>y=%{y:.4f}<br>f=%{z:.6f}<extra></extra>',
          },
          {
            type: 'scatter',
            mode: 'lines+markers',
            x: visibleHistory.map((item) => item.x),
            y: visibleHistory.map((item) => item.y),
            line: { color: meta.color, width: 3 },
            marker: { color: meta.color, size: 8, line: { color: '#111827', width: 1 } },
            text: visibleHistory.map((item) => `k=${item.iteration}<br>f=${round(item.f, 6)}`),
            hovertemplate: '%{text}<br>x=%{x:.4f}<br>y=%{y:.4f}<extra></extra>',
          },
        ]}
        layout={{
          autosize: true,
          margin: { l: 50, r: 14, t: 8, b: 42 },
          paper_bgcolor: 'rgba(0,0,0,0)',
          plot_bgcolor: '#fbfaf6',
          xaxis: { title: { text: 'x' }, gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          yaxis: { title: { text: 'y' }, gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          showlegend: false,
        }}
        config={plotConfig}
      />
    );
  }

  return (
    <PlotView
      className="plot"
      data={[
        {
          type: 'scatter3d',
          mode: 'lines+markers',
          x: visibleHistory.map((item) => item.x),
          y: visibleHistory.map((item) => item.y),
          z: visibleHistory.map((item) => item.z),
          line: { color: meta.color, width: 7 },
          marker: {
            color: visibleHistory.map((_, index) => index),
            colorscale: 'Viridis',
            size: 5,
            line: { color: '#111827', width: 0.8 },
          },
          text: visibleHistory.map((item) => `k=${item.iteration}<br>f=${round(item.f, 6)}`),
          hovertemplate: '%{text}<br>x=%{x:.4f}<br>y=%{y:.4f}<br>z=%{z:.4f}<extra></extra>',
        },
        {
          type: 'scatter3d',
          mode: 'markers',
          x: [history.at(-1).x],
          y: [history.at(-1).y],
          z: [history.at(-1).z],
          marker: { color: '#111827', size: 6, symbol: 'diamond' },
          hovertemplate: 'Финальная точка<extra></extra>',
        },
      ]}
      layout={{
        autosize: true,
        margin: { l: 0, r: 0, t: 8, b: 0 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        scene: {
          xaxis: { title: 'x', gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          yaxis: { title: 'y', gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          zaxis: { title: 'z', gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          camera: { eye: { x: 1.55, y: 1.35, z: 0.9 } },
        },
        showlegend: false,
      }}
      config={plotConfig}
    />
  );
}

function FunctionGraphPlot({ dimension, problem, history, visibleHistory, current, meta }) {
  if (dimension === 1) {
    const grid = buildCurveGrid(problem, history);

    return (
      <PlotView
        className="plot"
        data={[
          {
            type: 'scatter',
            mode: 'lines',
            x: grid.x,
            y: grid.y,
            fill: 'tozeroy',
            fillcolor: 'rgba(15, 118, 110, 0.13)',
            line: { color: '#0f766e', width: 3 },
            hovertemplate: 'x=%{x:.4f}<br>f=%{y:.6f}<extra></extra>',
          },
          {
            type: 'scatter',
            mode: 'markers',
            x: visibleHistory.map((item) => item.x),
            y: visibleHistory.map((item) => item.f),
            marker: { color: meta.color, size: 9, line: { color: '#111827', width: 1 } },
            text: visibleHistory.map((item) => `k=${item.iteration}`),
            hovertemplate: '%{text}<br>x=%{x:.4f}<br>f=%{y:.6f}<extra></extra>',
          },
        ]}
        layout={{
          autosize: true,
          margin: { l: 52, r: 14, t: 8, b: 42 },
          paper_bgcolor: 'rgba(0,0,0,0)',
          plot_bgcolor: '#fbfaf6',
          xaxis: { title: { text: 'x' }, gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          yaxis: { title: { text: 'f(x)' }, gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          showlegend: false,
        }}
        config={plotConfig}
      />
    );
  }

  const fixedZ = dimension === 3 ? current.z : 0;
  const grid = buildSurfaceGrid(problem, history, dimension, fixedZ, 46);

  return (
    <PlotView
      className="plot"
      data={[
        {
          type: 'surface',
          x: grid.x,
          y: grid.y,
          z: grid.z,
          colorscale: 'Viridis',
          opacity: 0.92,
          contours: { z: { show: true, usecolormap: true, project: { z: true } } },
          colorbar: { title: { text: 'f' } },
          hovertemplate:
            dimension === 2
              ? 'x=%{x:.4f}<br>y=%{y:.4f}<br>f=%{z:.6f}<extra></extra>'
              : `x=%{x:.4f}<br>y=%{y:.4f}<br>z=${round(fixedZ, 4)}<br>f=%{z:.6f}<extra></extra>`,
        },
        {
          type: 'scatter3d',
          mode: 'lines+markers',
          x: visibleHistory.map((item) => item.x),
          y: visibleHistory.map((item) => item.y),
          z: visibleHistory.map((item) => item.f),
          line: { color: meta.color, width: 6 },
          marker: { color: meta.color, size: 4 },
          text: visibleHistory.map((item) => item.iteration),
          hovertemplate: 'k=%{text}<br>x=%{x:.4f}<br>y=%{y:.4f}<br>f=%{z:.6f}<extra></extra>',
        },
      ]}
      layout={{
        autosize: true,
        margin: { l: 0, r: 0, t: 8, b: 0 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        scene: {
          xaxis: { title: 'x', gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          yaxis: { title: 'y', gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          zaxis: { title: 'f', gridcolor: '#d9e2d7', zerolinecolor: '#93a38f' },
          camera: { eye: { x: 1.45, y: 1.35, z: 0.95 } },
        },
        showlegend: false,
      }}
      config={plotConfig}
    />
  );
}

function ValuesPlot({ visibleHistory, meta }) {
  return (
    <PlotView
      className="plot"
      data={[
        {
          type: 'scatter',
          mode: 'lines+markers',
          x: visibleHistory.map((item) => item.iteration),
          y: visibleHistory.map((item) => item.f),
          line: { color: meta.color, width: 3 },
          marker: { color: meta.color, size: 7 },
          hovertemplate: 'k=%{x}<br>f=%{y:.8f}<extra></extra>',
        },
      ]}
      layout={{
        autosize: true,
        margin: { l: 48, r: 12, t: 18, b: 38 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: '#fbfaf6',
        xaxis: { title: { text: 'k' }, gridcolor: '#e7e1d4', zeroline: false },
        yaxis: { title: { text: 'f(x<sub>k</sub>)' }, gridcolor: '#e7e1d4', zeroline: false },
        showlegend: false,
      }}
      config={plotConfig}
    />
  );
}

function RatePlot({ visibleHistory, meta }) {
  const points = visibleHistory.filter((item) => item.q !== null && Number.isFinite(item.q));

  return (
    <PlotView
      className="plot"
      data={[
        {
          type: 'bar',
          x: points.map((item) => item.iteration),
          y: points.map((item) => item.q),
          marker: { color: meta.color },
          hovertemplate: 'k=%{x}<br>q=%{y:.6f}<extra></extra>',
        },
      ]}
      layout={{
        autosize: true,
        margin: { l: 48, r: 12, t: 18, b: 38 },
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: '#fbfaf6',
        xaxis: { title: { text: 'k' }, gridcolor: '#e7e1d4', zeroline: false },
        yaxis: { title: { text: 'q<sub>k</sub>' }, gridcolor: '#e7e1d4', zeroline: false },
        showlegend: false,
      }}
      config={plotConfig}
    />
  );
}

function IterationTable({ dimension, visibleHistory }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>k</th>
            <th>x</th>
            {dimension >= 2 && <th>y</th>}
            {dimension === 3 && <th>z</th>}
            <th>
              f<sub>k</sub>
            </th>
            <th>||grad||</th>
            <th>шаг</th>
            <th>
              q<sub>k</sub>
            </th>
          </tr>
        </thead>
        <tbody>
          {visibleHistory.map((item) => (
            <tr key={`${item.iteration}-${item.f}`}>
              <td>{item.iteration}</td>
              <td>{round(item.x, 5)}</td>
              {dimension >= 2 && <td>{round(item.y, 5)}</td>}
              {dimension === 3 && <td>{round(item.z, 5)}</td>}
              <td>{round(item.f, 7)}</td>
              <td>{round(item.gradNorm, 7)}</td>
              <td>{item.alpha === null ? '-' : round(item.alpha, 6)}</td>
              <td>{item.q === null ? '-' : round(item.q, 6)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function App() {
  const [dimension, setDimension] = useState(3);
  const [expression, setExpression] = useState(defaultExpression);
  const [startText, setStartText] = useState(startPoint.join('; '));
  const [formError, setFormError] = useState('');
  const [solution, setSolution] = useState(() => buildSolution(defaultExpression, startPoint, 3));
  const [activeMethod, setActiveMethod] = useState('gradient');
  const [visibleCount, setVisibleCount] = useState(1);
  const [isPlaying, setIsPlaying] = useState(false);

  const history = solution.histories[activeMethod];
  const meta = methodMeta[activeMethod];
  const visibleHistory = history.slice(0, visibleCount);
  const current = visibleHistory.at(-1);
  const final = history.at(-1);
  const averageQ = visibleHistory
    .slice(Math.max(0, visibleHistory.length - 6))
    .filter((item) => item.q !== null && Number.isFinite(item.q))
    .map((item) => item.q);
  const linearRate = averageQ.length ? averageQ.reduce((sum, value) => sum + value, 0) / averageQ.length : null;

  const applyTask = () => {
    try {
      const start = parseStartPoint(startText, dimension);
      const nextSolution = buildSolution(expression, start, dimension);
      setSolution(nextSolution);
      setFormError('');
      setVisibleCount(1);
      setIsPlaying(false);
    } catch (error) {
      setFormError(error.message);
    }
  };

  const changeDimension = (nextDimension) => {
    const presets = {
      1: { expression: defaultExpression1, start: startPoint1 },
      2: { expression: defaultExpression2, start: startPoint2 },
      3: { expression: defaultExpression, start: startPoint },
    };
    const nextExpression = presets[nextDimension].expression;
    const nextStart = presets[nextDimension].start;
    setDimension(nextDimension);
    setExpression(nextExpression);
    setStartText(nextStart.join('; '));
    setSolution(buildSolution(nextExpression, nextStart, nextDimension));
    setFormError('');
    setVisibleCount(1);
    setIsPlaying(false);
  };

  useEffect(() => {
    setVisibleCount(1);
    setIsPlaying(false);
  }, [activeMethod]);

  useEffect(() => {
    if (!isPlaying) return undefined;

    const timer = window.setInterval(() => {
      setVisibleCount((count) => {
        if (count >= history.length) {
          setIsPlaying(false);
          return count;
        }
        return count + 1;
      });
    }, 650);

    return () => window.clearInterval(timer);
  }, [history.length, isPlaying]);

  const nextPoint = () => setVisibleCount((count) => Math.min(history.length, count + 1));
  const reset = () => {
    setIsPlaying(false);
    setVisibleCount(1);
  };
  const finish = () => {
    setIsPlaying(false);
    setVisibleCount(history.length);
  };

  return (
    <main className="app-shell">
      <FunctionFormula
        dimension={dimension}
        onDimensionChange={changeDimension}
        expression={expression}
        setExpression={setExpression}
        startText={startText}
        setStartText={setStartText}
        onApply={applyTask}
        formError={formError}
        activeStart={solution.start}
      />

      <section className="workspace">
        <aside className="control-panel">
          <MethodTabs activeMethod={activeMethod} onChange={setActiveMethod} />

          <div className="button-row">
            <button className="icon-button primary" onClick={nextPoint} type="button" title="Следующая точка">
              <SkipForward size={18} />
              <span>Следующая</span>
            </button>
            <button
              className="icon-button"
              onClick={() => setIsPlaying((value) => !value)}
              type="button"
              title={isPlaying ? 'Пауза' : 'Автозапуск'}
            >
              {isPlaying ? <Pause size={18} /> : <Play size={18} />}
              <span>{isPlaying ? 'Пауза' : 'Старт'}</span>
            </button>
            <button className="square-button" onClick={finish} type="button" title="Показать все точки">
              <FastForward size={19} />
            </button>
            <button className="square-button" onClick={reset} type="button" title="Сбросить">
              <RotateCcw size={18} />
            </button>
          </div>

          <div className="metrics-grid">
            <Metric label="Итерация" value={`${current.iteration} / ${final.iteration}`} />
            <Metric label={<span>f(x<sub>k</sub>)</span>} value={round(current.f, 8)} />
            <Metric label="||grad||" value={round(current.gradNorm, 8)} />
            <Metric label={<span>q<sub>k</sub> среднее</span>} value={linearRate === null ? '-' : round(linearRate, 6)} />
          </div>

          <div className="method-note" style={{ borderColor: meta.color }}>
            <Target size={18} />
            <div>
              <strong>{formatPoint(final.point)}</strong>
              <span>
                f<sup>*</sup> ≈ {round(final.f, 9)}
              </span>
            </div>
          </div>

          <div className="method-note muted">
            <BarChart3 size={18} />
            <div>
              <strong>Линейная скорость</strong>
              <span>
                q<sub>k</sub> = |f<sub>k+1</sub> - f<sup>*</sup>| / |f<sub>k</sub> - f<sup>*</sup>|
              </span>
            </div>
          </div>
        </aside>

        <section className="plots-area">
          <div className="plot-panel large">
            <header>
              <h2>
                {dimension === 1
                  ? 'Точки на графике функции'
                  : dimension === 2
                    ? 'Траектория на плоскости'
                    : 'Траектория точек в R3'}
              </h2>
              <span>{meta.title}</span>
            </header>
            <TrajectoryPlot
              dimension={dimension}
              problem={solution.problem}
              history={history}
              visibleHistory={visibleHistory}
              meta={meta}
            />
          </div>

          <div className="plot-panel large">
            <header>
              <h2>
                {dimension === 1
                  ? 'График функции f(x)'
                  : dimension === 2
                    ? 'График функции f(x,y)'
                    : 'Срез функции f(x,y,z)'}
              </h2>
              <span>{dimension === 1 ? 'кривая' : dimension === 2 ? 'поверхность' : `z = ${round(current.z, 4)}`}</span>
            </header>
            <FunctionGraphPlot
              dimension={dimension}
              problem={solution.problem}
              history={history}
              visibleHistory={visibleHistory}
              current={current}
              meta={meta}
            />
          </div>

          <div className="plot-panel">
            <header>
              <h2>
                Значение f(x<sub>k</sub>)
              </h2>
              <span>{visibleHistory.length} точек</span>
            </header>
            <ValuesPlot visibleHistory={visibleHistory} meta={meta} />
          </div>

          <div className="plot-panel">
            <header>
              <h2>
                Оценка q<sub>k</sub>
              </h2>
              <span>{linearRate === null ? 'ожидание' : `≈ ${round(linearRate, 5)}`}</span>
            </header>
            <RatePlot visibleHistory={visibleHistory} meta={meta} />
          </div>
        </section>
      </section>

      <section className="table-section">
        <IterationTable dimension={dimension} visibleHistory={visibleHistory} />
      </section>
    </main>
  );
}
