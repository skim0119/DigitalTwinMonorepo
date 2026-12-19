const {chromium}=require(process.env.HOME+'/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{
const browser=await chromium.launch({headless:true,executablePath:'/Users/skim0119/Library/Caches/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-mac-arm64/chrome-headless-shell'});
try{
const tab=await browser.newPage({viewport:{width:1100,height:950}});
await tab.goto('file://'+process.cwd()+'/output/SpiRob-R3-pressure.html');
await tab.screenshot({path:'tmp/pdfs/demo.png',fullPage:true});
for(let i=0;i<10;i++){
 await tab.locator('label').nth(i).click();
 const active=tab.locator('section:visible');
 if(await active.count()!==1||await active.getAttribute('id')!=='case'+i||await active.locator('svg').count()!==3)throw Error('case failed '+i);
 console.log(i,await active.locator('b').allTextContents());
}
await tab.setViewportSize({width:390,height:850});
await tab.locator('label').nth(2).click();
if(await tab.evaluate(()=>document.body.scrollWidth>390))throw Error('narrow view overflow');
await tab.screenshot({path:'tmp/pdfs/phone.png',fullPage:true});
}finally{await browser.close()}
})()
