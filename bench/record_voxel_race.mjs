#!/usr/bin/env node
// Automated 1920x1080 60fps X-ready MP4 + 2560x1440 Contact Sheet recorder for ciru-ai/voxel-race.
//
// Usage:
//   # Dry-run test with built-in mock demo (CPU-only, ~35s):
//   node record_voxel_race.mjs --mock
//
//   # Live 8-agent race against local Splash server on :8895:
//   node record_voxel_race.mjs --config ~/tools/voxel-race/configs/qwen4-m5-ultra.local.json
//
// Options:
//   --mock                 Use voxel-race's built-in mock demo config (no GPU / LLM needed)
//   --config PATH          Path to voxel-race JSON config
//   --port PORT            Voxel-race server port (default: 7090)
//   --out-dir DIR          Output directory for MP4, contact-sheet.png, and race-results.json
//   --name PREFIX          Output filename prefix (default: voxel-race-<timestamp>)
//   --fps N                Output video FPS (default: 60)
//   --hold-worlds SEC      Seconds to showcase all 8 finished 3D worlds before leaderboard (default: 45)
//   --hold-board SEC       Seconds to hold the final leaderboard overlay (default: 8)
//   --max-x-sec SEC        If real-time MP4 exceeds this, also write an X-timeline MP4 (race sped up, 1x finale) (default: 135)
//   --timeout SEC          Max race timeout in seconds (default: 1800)

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn, execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';

const HOME = os.homedir();
const HARNESS_DIR = process.env.VOXEL_RACE_DIR || path.join(HOME, 'tools', 'voxel-race');
const FFMPEG = process.env.FFMPEG_BIN || '/opt/homebrew/bin/ffmpeg';
const FFPROBE = process.env.FFPROBE_BIN || '/opt/homebrew/bin/ffprobe';
const require = createRequire(path.join(HARNESS_DIR, 'package.json'));
const { chromium } = require('playwright');

const argv = process.argv.slice(2);
const hasFlag = (k) => argv.includes(k);
const getArg = (k, def = null) => {
  const i = argv.indexOf(k);
  return i >= 0 && i + 1 < argv.length ? argv[i + 1] : def;
};

const isMock = hasFlag('--mock');
const configPath = path.resolve(
  getArg(
    '--config',
    isMock
      ? path.join(HARNESS_DIR, 'race.config.json')
      : path.join(HARNESS_DIR, 'configs/qwen4-m5-ultra.local.json'),
  ),
);
const port = Number(getArg('--port', '7090'));
const outDir = path.resolve(
  getArg('--out-dir', path.join(HOME, 'Qwen4-35B-A3B-Mac-Studio-M5-Ultra', 'media', 'voxel-race')),
);
const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
const namePrefix = getArg('--name', `${isMock ? 'mock-voxel-race' : 'qwen4-m5-ultra-voxel-race'}-${stamp}`);
const fps = Number(getArg('--fps', '60'));
const holdWorldsSec = Number(getArg('--hold-worlds', '45'));
const holdBoardSec = Number(getArg('--hold-board', '8'));
const maxXSec = Number(getArg('--max-x-sec', '135'));
const timeoutSec = Number(getArg('--timeout', '1800'));

fs.mkdirSync(outDir, { recursive: true });
const baseUrl = `http://127.0.0.1:${port}`;
const mp4Path = path.join(outDir, `${namePrefix}-1080p${fps}.mp4`);

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitForServer(url, maxWaitMs = 30000) {
  const t0 = Date.now();
  while (Date.now() - t0 < maxWaitMs) {
    try {
      const r = await fetch(`${url}/api/settings`);
      if (r.ok) return true;
    } catch {}
    await sleep(250);
  }
  throw new Error(`voxel-race server did not become ready at ${url} within ${maxWaitMs}ms`);
}

function findLatestRunDir() {
  const runsRoot = path.join(HARNESS_DIR, 'runs');
  if (!fs.existsSync(runsRoot)) return null;
  const dirs = fs
    .readdirSync(runsRoot)
    .map((d) => {
      const p = path.join(runsRoot, d);
      const st = fs.statSync(p);
      return st.isDirectory() ? { p, mtime: st.mtimeMs } : null;
    })
    .filter(Boolean)
    .sort((a, b) => b.mtime - a.mtime);
  return dirs.length ? dirs[0].p : null;
}

async function main() {
  console.log(`[recorder] Starting voxel-race server (${isMock ? 'MOCK' : 'LIVE'}) on :${port}`);
  console.log(`[recorder] Config: ${configPath}`);
  console.log(`[recorder] Output MP4: ${mp4Path}`);

  const serverProc = spawn(
    process.execPath,
    [path.join(HARNESS_DIR, 'server.mjs'), '--config', configPath, '--port', String(port)],
    { cwd: HARNESS_DIR, stdio: ['ignore', 'pipe', 'pipe'] },
  );
  serverProc.stdout.on('data', (d) => process.stdout.write(`[server] ${d}`));
  serverProc.stderr.on('data', (d) => process.stderr.write(`[server:err] ${d}`));

  let browser = null;
  let ffmpeg = null;
  let keepaliveTimer = null;
  let lastFrameBuf = null;
  let framesWritten = 0;
  let ffmpegClosed = false;

  const cleanup = async () => {
    if (keepaliveTimer) clearInterval(keepaliveTimer);
    if (browser) {
      try { await browser.close(); } catch {}
      browser = null;
    }
    if (serverProc && !serverProc.killed) {
      serverProc.kill('SIGTERM');
    }
  };
  process.on('SIGINT', async () => { await cleanup(); process.exit(130); });
  process.on('SIGTERM', async () => { await cleanup(); process.exit(143); });

  try {
    await waitForServer(baseUrl);
    console.log('[recorder] Server ready. Launching Chromium 1920x1080 with hardware Metal WebGL...');

    browser = await chromium.launch({
      headless: true,
      args: [
        '--no-sandbox',
        '--enable-webgl',
        '--ignore-gpu-blocklist',
        '--use-gl=angle',
        '--use-angle=metal',
        '--enable-features=Vulkan,UseSkiaRenderer',
        '--window-size=1920,1080',
        '--hide-scrollbars',
      ],
    });
    const context = await browser.newContext({
      viewport: { width: 1920, height: 1080 },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();
    await page.goto(`${baseUrl}/?rec&boardDelay=manual`, { waitUntil: 'networkidle', timeout: 30000 });
    await sleep(800);

    // Start ffmpeg consuming wallclock-timestamped MJPEG frames from CDP Page.startScreencast
    ffmpeg = spawn(
      FFMPEG,
      [
        '-y',
        '-hide_banner',
        '-loglevel', 'warning',
        '-use_wallclock_as_timestamps', '1',
        '-f', 'image2pipe',
        '-vcodec', 'mjpeg',
        '-i', 'pipe:0',
        '-vf', `fps=${fps},scale=1920:1080:flags=lanczos:out_range=tv,format=yuv420p`,
        '-c:v', 'libx264',
        '-preset', 'fast',
        '-crf', '17',
        '-pix_fmt', 'yuv420p',
        '-color_range', 'tv',
        '-colorspace', 'bt709',
        '-color_primaries', 'bt709',
        '-color_trc', 'bt709',
        '-movflags', '+faststart',
        mp4Path,
      ],
      { stdio: ['pipe', 'inherit', 'inherit'] },
    );
    const ffmpegDone = new Promise((resolve, reject) => {
      ffmpeg.on('close', (code) => {
        ffmpegClosed = true;
        if (code === 0) resolve();
        else reject(new Error(`ffmpeg exited with code ${code}`));
      });
    });

    const writeFrame = (buf) => {
      if (!ffmpeg || ffmpegClosed || !ffmpeg.stdin.writable) return;
      lastFrameBuf = buf;
      framesWritten++;
      ffmpeg.stdin.write(buf);
    };

    const cdp = await context.newCDPSession(page);
    cdp.on('Page.screencastFrame', async ({ data, sessionId }) => {
      try {
        writeFrame(Buffer.from(data, 'base64'));
      } finally {
        try { await cdp.send('Page.screencastFrameAck', { sessionId }); } catch {}
      }
    });
    await cdp.send('Page.startScreencast', {
      format: 'jpeg',
      quality: 92,
      maxWidth: 1920,
      maxHeight: 1080,
      everyNthFrame: 1,
    });

    // Periodic keepalive write if DOM is static so wallclock timestamps stay bounded
    keepaliveTimer = setInterval(() => {
      if (lastFrameBuf && !ffmpegClosed) writeFrame(lastFrameBuf);
    }, 250);

    // Let initial idle frame settle for 1s, then start the 3-2-1-GO countdown!
    const recStartMs = Date.now();
    await sleep(1000);
    console.log('[recorder] Triggering race countdown (/api/start)...');
    const startRes = await fetch(`${baseUrl}/api/start`, { method: 'POST' });
    if (!startRes.ok) throw new Error(`POST /api/start failed: ${startRes.status}`);

    // Monitor SSE /events until race finishes
    const finished = await new Promise((resolve, reject) => {
      const ac = new AbortController();
      const timer = setTimeout(() => {
        ac.abort();
        reject(new Error(`Race timed out after ${timeoutSec}s`));
      }, timeoutSec * 1000);

      (async () => {
        try {
          const resp = await fetch(`${baseUrl}/events`, { signal: ac.signal });
          const dec = new TextDecoder();
          let buf = '';
          let lastPhase = '';
          let lastDoneCount = -1;
          for await (const chunk of resp.body) {
            buf += dec.decode(chunk, { stream: true });
            let idx;
            while ((idx = buf.indexOf('\n\n')) >= 0) {
              const block = buf.slice(0, idx);
              buf = buf.slice(idx + 2);
              const dataLines = block
                .split('\n')
                .filter((l) => l.startsWith('data:'))
                .map((l) => l.slice(5).trim())
                .join('\n');
              if (!dataLines) continue;
              let ev;
              try { ev = JSON.parse(dataLines); } catch { continue; }
              if (ev.phase && ev.phase !== lastPhase) {
                lastPhase = ev.phase;
                console.log(`[recorder] Phase -> ${ev.phase}`);
              }
              if (Array.isArray(ev.lanes)) {
                const doneCount = ev.lanes.filter((l) => l.done).length;
                if (doneCount !== lastDoneCount) {
                  lastDoneCount = doneCount;
                  const agg = ev.aggTps != null ? ` | agg ${Math.round(ev.aggTps)} tok/s` : '';
                  console.log(`[recorder] Worlds finished: ${doneCount}/${ev.lanes.length}${agg}`);
                }
              }
              if (ev.phase === 'finished') {
                clearTimeout(timer);
                ac.abort();
                resolve(ev);
                return;
              }
            }
          }
        } catch (err) {
          if (err.name !== 'AbortError') {
            clearTimeout(timer);
            reject(err);
          }
        }
      })();
    });

    const raceEndSec = Math.max(1, (Date.now() - recStartMs) / 1000);
    console.log(`[recorder] All worlds finished at ${raceEndSec.toFixed(1)}s! Holding ${holdWorldsSec}s on live 3D worlds...`);
    await sleep(holdWorldsSec * 1000);

    console.log(`[recorder] Opening leaderboard ('L') for ${holdBoardSec}s...`);
    await page.evaluate(() => {
      window.focus();
      if (typeof showBoard === 'function') showBoard();
      else window.dispatchEvent(new KeyboardEvent('keydown', { key: 'l', bubbles: true }));
    });
    await sleep(holdBoardSec * 1000);

    // Flush one final frame and cleanly stop screencast + ffmpeg
    if (lastFrameBuf) writeFrame(lastFrameBuf);
    clearInterval(keepaliveTimer);
    keepaliveTimer = null;
    await cdp.send('Page.stopScreencast');
    ffmpeg.stdin.end();
    await ffmpegDone;
    console.log(`[recorder] Encoded ${framesWritten} captured frames -> ${mp4Path}`);

    // Wait up to 60s for automatic 2560x1440 contact-sheet.png generation
    const runDir = findLatestRunDir();
    if (runDir) {
      const sheetSrc = path.join(runDir, 'contact-sheet.png');
      const resSrc = path.join(runDir, 'race-results.json');
      console.log(`[recorder] Waiting for 2560x1440 contact-sheet.png in ${runDir}...`);
      const t0 = Date.now();
      while (Date.now() - t0 < 60000 && !fs.existsSync(sheetSrc)) {
        await sleep(500);
      }
      if (fs.existsSync(sheetSrc)) {
        const sheetDst = path.join(outDir, `${namePrefix}-contact-sheet.png`);
        fs.copyFileSync(sheetSrc, sheetDst);
        console.log(`[recorder] Saved contact sheet -> ${sheetDst}`);
      } else {
        console.warn('[recorder] Warning: contact-sheet.png did not appear within 60s');
      }
      if (fs.existsSync(resSrc)) {
        const resDst = path.join(outDir, `${namePrefix}-results.json`);
        fs.copyFileSync(resSrc, resDst);
        console.log(`[recorder] Saved race results -> ${resDst}`);
      }
    }

    // Check MP4 duration; if > maxXSec, produce an X-timeline highlight MP4:
    // speeds up the build race portion while keeping the post-finish 3D showcase + scorecard at 1x real-time!
    const durStr = execFileSync(
      FFPROBE,
      ['-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', mp4Path],
      { encoding: 'utf8' },
    ).trim();
    const duration = Number(durStr);
    console.log(`[recorder] Real-time MP4 duration: ${duration.toFixed(2)}s (raceEnd=${raceEndSec.toFixed(2)}s)`);
    if (duration > maxXSec) {
      const finaleSec = Math.max(0, duration - raceEndSec);
      const targetRaceBudget = Math.max(30, maxXSec - finaleSec);
      const speed = Math.max(2, Math.ceil(raceEndSec / targetRaceBudget));
      const fastPath = path.join(outDir, `${namePrefix}-${speed}x-race-1x-finale-x-ready.mp4`);
      console.log(`[recorder] Creating ${speed}x race + 1x finale (${finaleSec.toFixed(1)}s) X-ready MP4 (${fastPath})...`);
      const splitT = Math.min(raceEndSec, Math.max(1, duration - 1)).toFixed(3);
      const filterComplex =
        `[0:v]trim=0:${splitT},setpts=(PTS-STARTPTS)/${speed},fps=${fps}[race];` +
        `[0:v]trim=${splitT},setpts=PTS-STARTPTS,fps=${fps}[finale];` +
        `[race][finale]concat=n=2:v=1:a=0,format=yuv420p[v]`;
      execFileSync(
        FFMPEG,
        [
          '-y', '-hide_banner', '-loglevel', 'warning',
          '-i', mp4Path,
          '-filter_complex', filterComplex,
          '-map', '[v]',
          '-c:v', 'libx264', '-preset', 'fast', '-crf', '18',
          '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
          fastPath,
        ],
        { stdio: 'inherit' },
      );
      console.log(`[recorder] Saved X-ready timelapse -> ${fastPath}`);
    }

    console.log('[recorder] DONE!');
  } finally {
    await cleanup();
  }
}

main().catch((err) => {
  console.error('[recorder] FATAL:', err);
  process.exit(1);
});
