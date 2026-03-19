/**
 * Lights Out — TypeScript IL game spec using @engine SDK.
 *
 * 5x5 grid of lights (on/off). Clicking a cell toggles it and its
 * orthogonal neighbors. Goal: turn all lights off. Generates solvable
 * puzzles by working backward from a solved state. AI uses known
 * toggle strategies. Tracks move count.
 */

import { defineGame } from '@engine/core';
import { consumeAction } from '@engine/input';
import {
  clearCanvas, drawRoundedRect,
  drawLabel, drawGameOver,
} from '@engine/render';
import { drawTouchOverlay } from '@engine/touch';

// ── Constants ───────────────────────────────────────────────────────

var GRID_SIZE = 5;
var CANVAS_W = 400;
var CANVAS_H = 480;

var CELL_SIZE = 60;
var CELL_GAP = 6;
var GRID_W = GRID_SIZE * (CELL_SIZE + CELL_GAP) - CELL_GAP;
var GRID_X = (CANVAS_W - GRID_W) / 2;
var GRID_Y = 100;

var BG_COLOR = '#121212';
var LIGHT_ON_COLOR = '#FDD835';
var LIGHT_OFF_COLOR = '#333333';
var LIGHT_ON_GLOW = '#FFF176';
var CURSOR_COLOR = '#42A5F5';
var TEXT_COLOR = '#e0e0e0';

var AI_MOVE_DELAY = 400;

// ── Game Definition ─────────────────────────────────────────────────

var game = defineGame({
  display: {
    type: 'custom',
    width: GRID_SIZE,
    height: GRID_SIZE,
    cellSize: CELL_SIZE,
    canvasWidth: CANVAS_W,
    canvasHeight: CANVAS_H,
    offsetX: GRID_X,
    offsetY: GRID_Y,
    background: BG_COLOR,
  },
  input: {
    up:      { keys: ['ArrowUp', 'w'] },
    down:    { keys: ['ArrowDown', 's'] },
    left:    { keys: ['ArrowLeft', 'a'] },
    right:   { keys: ['ArrowRight', 'd'] },
    select:  { keys: [' ', 'Enter'] },
    restart: { keys: ['r', 'R'] },
  },
});

// ── Resources ───────────────────────────────────────────────────────

game.resource('state', {
  score: 0,
  gameOver: false,
  won: false,
  moves: 0,
  message: 'Turn all lights off!',
});

game.resource('board', {
  grid: [],          // [row][col] = true (on) / false (off)
  solution: [],      // Sequence of [r, c] moves to solve
  initialized: false,
});

game.resource('_cursor', { row: 2, col: 2 });

game.resource('_aiTimer', { elapsed: 0 });

game.resource('_aiState', {
  solutionIndex: 0,
  phase: 'thinking',  // 'thinking' | 'pressing' | 'waiting'
});

// ── Helper: toggle cell + neighbors ─────────────────────────────────

function toggleCell(grid, r, c) {
  var directions = [
    [0, 0], [-1, 0], [1, 0], [0, -1], [0, 1],
  ];
  for (var i = 0; i < directions.length; i++) {
    var nr = r + directions[i][0];
    var nc = c + directions[i][1];
    if (nr >= 0 && nr < GRID_SIZE && nc >= 0 && nc < GRID_SIZE) {
      grid[nr][nc] = !grid[nr][nc];
    }
  }
}

// ── Helper: check if all lights are off ─────────────────────────────

function allOff(grid) {
  for (var r = 0; r < GRID_SIZE; r++) {
    for (var c = 0; c < GRID_SIZE; c++) {
      if (grid[r][c]) return false;
    }
  }
  return true;
}

// ── Helper: generate solvable puzzle ────────────────────────────────

function generatePuzzle() {
  // Start from all-off state and apply random toggles
  var grid = [];
  for (var r = 0; r < GRID_SIZE; r++) {
    grid.push(new Array(GRID_SIZE).fill(false));
  }

  // Apply random moves to create a solvable puzzle
  var moves = [];
  var numMoves = 5 + Math.floor(Math.random() * 8); // 5-12 random moves

  for (var i = 0; i < numMoves; i++) {
    var mr = Math.floor(Math.random() * GRID_SIZE);
    var mc = Math.floor(Math.random() * GRID_SIZE);
    toggleCell(grid, mr, mc);
    moves.push([mr, mc]);
  }

  // If puzzle ended up solved, add one more move
  if (allOff(grid)) {
    var ar = Math.floor(Math.random() * GRID_SIZE);
    var ac = Math.floor(Math.random() * GRID_SIZE);
    toggleCell(grid, ar, ac);
    moves.push([ar, ac]);
  }

  return { grid: grid, moves: moves };
}

// ── Helper: compute optimal solution using Gaussian elimination ─────

function computeSolution(grid) {
  // Lights Out can be solved by Gaussian elimination over GF(2).
  // We build an augmented matrix for the 25 equations and solve.
  var n = GRID_SIZE * GRID_SIZE;

  // Build augmented matrix [A | b] where A encodes toggle effects
  var matrix = [];
  for (var i = 0; i < n; i++) {
    var row = new Array(n + 1).fill(0);
    // Cell i is at (i / GRID_SIZE, i % GRID_SIZE)
    var ri = Math.floor(i / GRID_SIZE);
    var ci = i % GRID_SIZE;

    // Toggle button j affects cell i if j is i or adjacent to i
    for (var j = 0; j < n; j++) {
      var rj = Math.floor(j / GRID_SIZE);
      var cj = j % GRID_SIZE;
      var dist = Math.abs(ri - rj) + Math.abs(ci - cj);
      if (dist === 0 || dist === 1) {
        row[j] = 1;
      }
    }

    // RHS: current state of cell i (we want to toggle lit cells)
    row[n] = grid[ri][ci] ? 1 : 0;
    matrix.push(row);
  }

  // Gaussian elimination over GF(2)
  var pivotRow = 0;
  var pivotCols = [];
  for (var col = 0; col < n && pivotRow < n; col++) {
    // Find pivot
    var found = -1;
    for (var row2 = pivotRow; row2 < n; row2++) {
      if (matrix[row2][col] === 1) { found = row2; break; }
    }
    if (found === -1) continue;

    // Swap
    var temp = matrix[pivotRow];
    matrix[pivotRow] = matrix[found];
    matrix[found] = temp;

    pivotCols.push({ col: col, row: pivotRow });

    // Eliminate
    for (var row3 = 0; row3 < n; row3++) {
      if (row3 !== pivotRow && matrix[row3][col] === 1) {
        for (var k = 0; k <= n; k++) {
          matrix[row3][k] ^= matrix[pivotRow][k];
        }
      }
    }
    pivotRow++;
  }

  // Read solution
  var solution = new Array(n).fill(0);
  for (var p = 0; p < pivotCols.length; p++) {
    solution[pivotCols[p].col] = matrix[pivotCols[p].row][n];
  }

  // Convert to [r, c] pairs
  var moves = [];
  for (var idx = 0; idx < n; idx++) {
    if (solution[idx] === 1) {
      moves.push([Math.floor(idx / GRID_SIZE), idx % GRID_SIZE]);
    }
  }

  return moves;
}

// ── Init System ─────────────────────────────────────────────────────

game.system('init', function initSystem(world, _dt) {
  var board = world.getResource('board');
  if (board.initialized) return;
  board.initialized = true;

  var puzzle = generatePuzzle();
  board.grid = puzzle.grid;

  // Compute optimal solution for AI
  board.solution = computeSolution(board.grid);

  var aiState = world.getResource('_aiState');
  aiState.solutionIndex = 0;
  aiState.phase = 'thinking';
});

// ── Restart System ──────────────────────────────────────────────────

game.system('restart', function restartSystem(world, _dt) {
  var input = world.getResource('input');
  var state = world.getResource('state');

  if (consumeAction(input, 'restart') && state.gameOver) {
    state.score = 0;
    state.gameOver = false;
    state.won = false;
    state.moves = 0;
    state.message = 'Turn all lights off!';

    var board = world.getResource('board');
    board.initialized = false;

    var timer = world.getResource('_aiTimer');
    timer.elapsed = 0;

    var cursor = world.getResource('_cursor');
    cursor.row = 2;
    cursor.col = 2;
  }
});

// ── Helper: process a press ─────────────────────────────────────────

function pressCell(board, state, r, c) {
  if (state.gameOver) return;

  toggleCell(board.grid, r, c);
  state.moves++;

  if (allOff(board.grid)) {
    state.gameOver = true;
    state.won = true;
    // Score inversely proportional to moves
    state.score = Math.max(10, 1000 - state.moves * 30);
    state.message = 'Solved in ' + state.moves + ' moves!';
  } else {
    state.message = 'Moves: ' + state.moves;
  }
}

// ── Player Input System ─────────────────────────────────────────────

game.system('playerInput', function playerInputSystem(world, _dt) {
  var gm = world.getResource('gameMode');
  if (!gm || gm.mode !== 'playerVsAi') return;

  var state = world.getResource('state');
  if (state.gameOver) return;

  var input = world.getResource('input');
  var cursor = world.getResource('_cursor');
  var board = world.getResource('board');

  if (consumeAction(input, 'up') && cursor.row > 0) cursor.row--;
  if (consumeAction(input, 'down') && cursor.row < GRID_SIZE - 1) cursor.row++;
  if (consumeAction(input, 'left') && cursor.col > 0) cursor.col--;
  if (consumeAction(input, 'right') && cursor.col < GRID_SIZE - 1) cursor.col++;

  if (consumeAction(input, 'select')) {
    pressCell(board, state, cursor.row, cursor.col);
  }
});

// ── AI System ───────────────────────────────────────────────────────

game.system('ai', function aiSystem(world, dt) {
  var gm = world.getResource('gameMode');
  if (gm && gm.mode === 'playerVsAi') return;

  var state = world.getResource('state');
  if (state.gameOver) return;

  var timer = world.getResource('_aiTimer');
  var aiState = world.getResource('_aiState');
  var board = world.getResource('board');

  timer.elapsed += dt;

  if (aiState.phase === 'thinking') {
    if (timer.elapsed < AI_MOVE_DELAY) return;
    timer.elapsed = 0;

    // If we've exhausted the precomputed solution, recompute
    if (aiState.solutionIndex >= board.solution.length) {
      board.solution = computeSolution(board.grid);
      aiState.solutionIndex = 0;
      if (board.solution.length === 0) return; // Already solved or unsolvable
    }

    aiState.phase = 'pressing';
    state.message = 'AI is solving...';
    return;
  }

  if (aiState.phase === 'pressing') {
    if (timer.elapsed < AI_MOVE_DELAY / 2) return;
    timer.elapsed = 0;

    if (aiState.solutionIndex < board.solution.length) {
      var move = board.solution[aiState.solutionIndex];
      pressCell(board, state, move[0], move[1]);
      aiState.solutionIndex++;
    }

    aiState.phase = 'waiting';
    return;
  }

  if (aiState.phase === 'waiting') {
    if (timer.elapsed < AI_MOVE_DELAY / 2) return;
    timer.elapsed = 0;
    aiState.phase = 'thinking';
  }
});

// ── Render System ───────────────────────────────────────────────────

game.system('render', function renderSystem(world, _dt) {
  var renderer = world.getResource('renderer');
  if (!renderer) return;

  var ctx = renderer.ctx;
  var state = world.getResource('state');
  var board = world.getResource('board');
  var cursor = world.getResource('_cursor');
  var gm = world.getResource('gameMode');
  var isPlayer = gm && gm.mode === 'playerVsAi';

  clearCanvas(ctx, BG_COLOR);

  // ── Title ──
  drawLabel(ctx, 'LIGHTS OUT', CANVAS_W / 2, 30, {
    color: LIGHT_ON_COLOR, fontSize: 24, align: 'center',
  });

  // ── HUD ──
  drawLabel(ctx, 'Moves: ' + state.moves, 20, 65, {
    color: TEXT_COLOR, fontSize: 14,
  });
  drawLabel(ctx, 'Score: ' + state.score, CANVAS_W - 20, 65, {
    color: '#888', fontSize: 14, align: 'right',
  });

  // ── Count lights on ──
  var lightsOn = 0;
  for (var cr = 0; cr < GRID_SIZE; cr++) {
    for (var cc = 0; cc < GRID_SIZE; cc++) {
      if (board.grid[cr] && board.grid[cr][cc]) lightsOn++;
    }
  }
  drawLabel(ctx, 'Lights on: ' + lightsOn, CANVAS_W / 2, 65, {
    color: lightsOn === 0 ? '#4CAF50' : '#FF9800', fontSize: 14, align: 'center',
  });

  // ── Draw grid ──
  for (var r = 0; r < GRID_SIZE; r++) {
    for (var c = 0; c < GRID_SIZE; c++) {
      var cx = GRID_X + c * (CELL_SIZE + CELL_GAP);
      var cy = GRID_Y + r * (CELL_SIZE + CELL_GAP);
      var isOn = board.grid[r] && board.grid[r][c];

      if (isOn) {
        // Glow effect
        ctx.shadowColor = LIGHT_ON_GLOW;
        ctx.shadowBlur = 15;
        drawRoundedRect(ctx, cx, cy, CELL_SIZE, CELL_SIZE, 8, LIGHT_ON_COLOR);
        ctx.shadowBlur = 0;

        // Inner highlight
        drawRoundedRect(ctx, cx + 8, cy + 8, CELL_SIZE - 16, CELL_SIZE - 16, 4, LIGHT_ON_GLOW);
      } else {
        drawRoundedRect(ctx, cx, cy, CELL_SIZE, CELL_SIZE, 8, LIGHT_OFF_COLOR);

        // Subtle border
        ctx.strokeStyle = '#444';
        ctx.lineWidth = 1;
        ctx.strokeRect(cx + 1, cy + 1, CELL_SIZE - 2, CELL_SIZE - 2);
      }

      // Cursor highlight
      if (isPlayer && !state.gameOver && r === cursor.row && c === cursor.col) {
        ctx.strokeStyle = CURSOR_COLOR;
        ctx.lineWidth = 3;
        ctx.strokeRect(cx - 2, cy - 2, CELL_SIZE + 4, CELL_SIZE + 4);
      }
    }
  }

  // ── Message ──
  var msgY = GRID_Y + GRID_SIZE * (CELL_SIZE + CELL_GAP) + 25;
  drawLabel(ctx, state.message, CANVAS_W / 2, msgY, {
    color: '#888', fontSize: 14, align: 'center',
  });

  // ── Hint: show adjacent indicators ──
  if (isPlayer && !state.gameOver) {
    var hintY = msgY + 25;
    drawLabel(ctx, 'Clicking toggles the cell + its neighbors', CANVAS_W / 2, hintY, {
      color: '#555', fontSize: 11, align: 'center',
    });
  }

  // ── Controls hint ──
  if (!state.gameOver) {
    drawLabel(ctx, '\u2190\u2192\u2191\u2193 move  ENTER toggle  R restart', CANVAS_W / 2, CANVAS_H - 15, {
      color: '#444', fontSize: 11, align: 'center',
    });
  }

  // ── Game Over ──
  if (state.gameOver) {
    drawGameOver(ctx, GRID_X - 10, GRID_Y - 10, GRID_W + 20, GRID_SIZE * (CELL_SIZE + CELL_GAP) + 20, {
      title: state.won ? 'SOLVED!' : 'GAME OVER',
      titleColor: state.won ? '#4CAF50' : '#E53935',
      subtitle: state.moves + ' moves | Score: ' + state.score + ' | Press R',
    });
  }

  drawTouchOverlay(ctx, ctx.canvas.width, ctx.canvas.height);
});

export default game;
