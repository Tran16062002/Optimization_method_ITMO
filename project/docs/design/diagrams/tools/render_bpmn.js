// node render_bpmn.js in.bpmn out.svg out.png  (npm install bpmn-js playwright)
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const xml = fs.readFileSync(process.argv[2], 'utf8');
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 3200, height: 1200 }, deviceScaleFactor: 1.6 });
  await page.setContent(`<html><head><style>body{margin:0;background:#fff;font-family:'DejaVu Sans'} #c{width:3200px;height:1200px}</style></head><body><div id="c"></div></body></html>`);
  await page.addScriptTag({ path: require.resolve('bpmn-js/dist/bpmn-viewer.production.min.js') });
  const res = await page.evaluate(async (xml) => {
    const v = new BpmnJS({ container: '#c' });
    const r = await v.importXML(xml);
    v.get('canvas').zoom('fit-viewport', 'auto');
    const { svg } = await v.saveSVG();
    return { warnings: r.warnings.map(w => w.message), svg };
  }, xml);
  console.log('warnings:', res.warnings);
  fs.writeFileSync(process.argv[3], res.svg);
  const el = await page.$('#c svg');
  await page.setContent(`<html><body style="margin:0;background:#fff">${res.svg}</body></html>`);
  const s = await page.$('svg');
  await s.screenshot({ path: process.argv[4] });
  await browser.close();
})();
