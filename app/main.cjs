// Student Analysis: desktop window for the Phase 1 data checks.
// The window shows a page served by a local Python server (server.py). This app starts the
// server on a free 127.0.0.1 port when it opens and stops it when it closes.
const { app, BrowserWindow, dialog, Menu, shell } = require('electron');
const fs = require('node:fs');
const path = require('node:path');
const net = require('node:net');
const http = require('node:http');
const { spawn, execFileSync } = require('node:child_process');

const SERVER = path.join(__dirname, 'server.py');
// The project's own Python with the libraries it needs: app/python in the copy shared as a zip, .venv
// after "Create Desktop Icon.bat" ran in a clone. Without either, the computer's Python is used.
const OWN_PYTHON = [
  path.join(__dirname, 'python', 'python.exe'),
  path.join(__dirname, '..', '.venv', 'Scripts', 'python.exe'),
].find((file) => fs.existsSync(file));
const APP_ID = 'AISlop.StudentDataInspector';
const BLUE = '#2b3a8c';                                   // the left panel, as in styles.css
const BUTTONS = { color: '#ffffff', symbolColor: '#1d2340', height: 44 };   // over the white top strip

app.setAppUserModelId(APP_ID);

// "Create Desktop Icon.bat" starts the app with --desktop-icon: put a shortcut to this folder on the
// desktop (replacing an older one), then open as usual. DI_DESKTOP=<folder> is for testing.
if (process.argv.includes('--desktop-icon')) {
  const link = path.join(process.env.DI_DESKTOP || app.getPath('desktop'), 'Student Analysis.lnk');
  const made = shell.writeShortcutLink(link, 'create', {
    target: process.execPath,
    args: `"${__dirname}"`,
    cwd: __dirname,
    icon: path.join(__dirname, 'icon.ico'),
    iconIndex: 0,
    appUserModelId: APP_ID,
    description: 'Student Analysis',
  });
  if (!made) dialog.showErrorBox('Student Analysis', `The desktop icon could not be created: ${link}`);
}

const FONT = fs.readFileSync(path.join(__dirname, 'public', 'fonts', 'BricolageGrotesque.woff2')).toString('base64');

// A plain page shown while the server loads, or when it fails.
const notice = (title, text) => 'data:text/html;charset=utf-8,' + encodeURIComponent(`<!doctype html>
<html><head><style>
  @font-face{font-family:'Bricolage Grotesque';src:url(data:font/woff2;base64,${FONT}) format('woff2');font-weight:400 700}
  html,body{margin:0;height:100%;background:#fff;font:20px/1.45 'Bricolage Grotesque','Segoe UI',sans-serif;user-select:none}
  .top{position:fixed;inset:0 0 auto;height:44px;-webkit-app-region:drag}
  .say{box-sizing:border-box;width:37%;height:100%;background:${BLUE};color:#dfe4ff;padding:92px 36px 40px 56px;overflow:auto}
  h1{margin:0 0 24px;color:#fff;font:700 54px/1.08 'Bricolage Grotesque','Segoe UI',sans-serif;letter-spacing:-.025em} p{margin:0;white-space:pre-line;overflow-wrap:anywhere}
</style></head><body><div class="top"></div><div class="say"><h1>${title}</h1><p>${text.replace(/</g, '&lt;')}</p></div></body></html>`);

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  let win = null;
  let server = null;
  let log = '';

  const freePort = () => new Promise((resolve, reject) => {
    const s = net.createServer();
    s.unref();
    s.on('error', reject);
    s.listen(0, '127.0.0.1', () => { const { port } = s.address(); s.close(() => resolve(port)); });
  });

  async function startServer() {
    const port = await freePort();
    // "py" (the Windows Python launcher) hands off to the real interpreter and exits, so it is only
    // asked where Python is; the server then runs under that python.exe, the process stopped on close.
    let python = OWN_PYTHON;
    let flags = ['-s', '-E'];   // our own Python ignores libraries and settings from any other Python
    if (!OWN_PYTHON) try {
      flags = [];
      python = execFileSync('py', ['-c', 'import sys; print(sys.executable)'], { windowsHide: true }).toString().trim();
    } catch (e) {
      return win?.loadURL(notice('Python was not found', `Could not run "py": ${e.message}`));
    }
    server = spawn(python, [...flags, '-u', SERVER, '--port', String(port)], { cwd: path.dirname(__dirname), windowsHide: true });
    server.on('error', (e) => win?.loadURL(notice('Python was not found', `Could not start ${python}: ${e.message}`)));
    const onData = (d) => {
      const text = d.toString();
      log = (log + text).slice(-4000);
      if (text.includes(`READY ${port}`)) waitForHealth(port);
    };
    server.stdout.on('data', onData);
    server.stderr.on('data', onData);
    server.on('exit', (code) => {
      server = null;
      if (app.isQuitting) return;
      const last = log.trim().split('\n').slice(-6).join('\n');
      win?.loadURL(notice('The data could not be read', `Exit code ${code}.\n${last}`));
    });
  }

  function waitForHealth(port, tries = 0) {
    const req = http.get({ host: '127.0.0.1', port, path: '/api/screens', timeout: 2000 }, (res) => {
      res.resume();
      if (res.statusCode === 200) { win?.loadURL(`http://127.0.0.1:${port}/`).then(selfTest); } else retry();
    });
    req.on('error', retry);
    req.on('timeout', () => req.destroy());
    function retry() { if (server && tries < 100) setTimeout(() => waitForHealth(port, tries + 1), 150); }
  }

  // Self-test: with DI_SHOT=<file.png> set, save a picture of the loaded window, then quit.
  // DI_KEY=Right,Right presses those keys first, to picture another screen.
  async function selfTest() {
    const file = process.env.DI_SHOT;
    if (!file) return;
    const page = win.webContents;
    page.setBackgroundThrottling(false);   // keep drawing when another window covers this one
    const pause = (ms) => new Promise((r) => setTimeout(r, ms));
    for (let i = 0; i < 100 && !(await page.executeJavaScript('document.body.dataset.screen')); i++) await pause(200);
    await pause(2000);                     // keys sent while the window is still opening can get lost
    for (const keyCode of (process.env.DI_KEY || '').split(',').filter(Boolean)) {
      for (const type of ['keyDown', 'keyUp']) page.sendInputEvent({ type, keyCode });
      await pause(200);
    }
    await pause(600);
    console.log(`screen: ${await page.executeJavaScript('document.body.dataset.screen')}`);
    const img = await page.capturePage();
    fs.writeFileSync(file, img.toPNG());
    app.quit();
  }

  // Stops our own server (and anything it started) and waits, so nothing is left after the app quits.
  function stopServer() {
    if (!server || server.exitCode !== null) return;
    try { execFileSync('taskkill', ['/PID', String(server.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' }); } catch { /* gone */ }
  }

  function createWindow() {
    win = new BrowserWindow({
      width: 1320, height: 880, minWidth: 1100, minHeight: 700,
      title: 'Student Analysis',
      icon: path.join(__dirname, 'icon.ico'),
      backgroundColor: '#ffffff',
      titleBarStyle: 'hidden',
      titleBarOverlay: BUTTONS,
      show: false,
      webPreferences: { contextIsolation: true, sandbox: true },
    });
    win.setAppDetails({
      appId: APP_ID,
      appIconPath: path.join(__dirname, 'icon.ico'),
      relaunchCommand: `"${process.execPath}" "${__dirname}"`,
      relaunchDisplayName: 'Student Analysis',
    });
    win.once('ready-to-show', () => win.show());
    win.loadURL(notice('Reading the data', 'This takes a few seconds.'));
    win.webContents.setWindowOpenHandler(({ url }) => { if (/^https?:/i.test(url)) shell.openExternal(url); return { action: 'deny' }; });
    win.webContents.on('will-navigate', (e, url) => { if (!url.startsWith('http://127.0.0.1:')) e.preventDefault(); });
  }

  app.on('second-instance', () => { if (!win) return; if (win.isMinimized()) win.restore(); win.focus(); });
  app.whenReady().then(() => {
    Menu.setApplicationMenu(null);
    createWindow();
    startServer();
  });
  app.on('before-quit', () => { app.isQuitting = true; stopServer(); });
  app.on('window-all-closed', () => { app.isQuitting = true; stopServer(); app.quit(); });
}
