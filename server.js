const fs=require('fs'), path=require('path'), http=require('http')
const build=require('./build')
let revision=Date.now(), timer, error=''
let last=''
function snapshot(){
  const parts=[]
  function visit(file){
    const stat=fs.lstatSync(file,{throwIfNoEntry:false})
    if(!stat||stat.isSymbolicLink())return
    if(stat.isDirectory()){
      for(const child of fs.readdirSync(file))visit(path.join(file,child))
    }else parts.push([file,stat.mtimeMs,stat.size])
  }
  for(const file of ['papers','site.yaml','versions.yaml','style.css','ui.js','cover.jpg'])visit(file)
  return JSON.stringify(parts)
}
function rebuild(){
  clearTimeout(timer)
  try{build(true); error=''}catch(e){error=e.message;console.error(error)}
  last=snapshot()
  revision=Date.now()
  return error
}
function changed(){
  clearTimeout(timer)
  timer=setTimeout(()=>{if(snapshot()!==last)rebuild()},250)
}
rebuild()
fs.watch('papers',{recursive:true},changed)
fs.watch('.',(_,file)=>{
  if(['site.yaml','versions.yaml','cover.jpg','style.css','ui.js'].includes(file)) changed()
})
const types={'.html':'text/html; charset=utf-8','.css':'text/css','.js':'text/javascript',
  '.jpg':'image/jpeg','.jpeg':'image/jpeg','.png':'image/png','.webp':'image/webp',
  '.gif':'image/gif','.svg':'image/svg+xml','.avif':'image/avif','.woff2':'font/woff2'}
function serve(req,res){
  res.setHeader('Cache-Control','no-store')
  const name=req.url.split('?')[0].slice(1)||'index.html'
  if(!['localhost:4321','127.0.0.1:4321','[::1]:4321'].includes(req.headers.host)){
    res.writeHead(403);return res.end()
  }
  res.setHeader('X-Frame-Options','DENY')
  res.setHeader('X-Content-Type-Options','nosniff')
  if(name==='manage')return require('./manager').handle(req,res,rebuild)
  if(name.endsWith('.svg'))res.setHeader('Content-Security-Policy',"sandbox; default-src 'none'; style-src 'unsafe-inline'")
  if(name==='revision') return res.end(String(revision))
  if(error && name.endsWith('.html')){
    res.writeHead(500,{'Content-Type':'text/plain; charset=utf-8'})
    return res.end('请检查配置并刷新页面\n'+error)
  }
  if(!/^(?:fonts\/)?[\w.-]+$/.test(name)||!fs.statSync('.preview/'+name,{throwIfNoEntry:false})?.isFile()){
    res.writeHead(404,{'Content-Type':'text/html; charset=utf-8'})
    return res.end(fs.existsSync('.preview/404.html')?fs.readFileSync('.preview/404.html'):'404')
  }
  res.setHeader('Content-Type',types[path.extname(name)]||({'.xml':'application/xml; charset=utf-8','.txt':'text/plain; charset=utf-8'}[path.extname(name)])||'application/octet-stream')
  if(name.endsWith('.html')){
    const script=`<script>setInterval(async()=>{try{if(await (await fetch('/revision')).text()!=='${revision}')location.reload()}catch{}},1000)</script>`
    return res.end(fs.readFileSync('.preview/'+name,'utf8').replace('</nav>', '<a href="/manage" target="_blank">'+require('./icons')('manage')+'管理</a></nav>').replace('</body>',script+'</body>'))
  }
  fs.createReadStream('.preview/'+name).on('error',()=>res.destroy()).pipe(res)
}
for(const host of ['127.0.0.1','::1']) http.createServer(serve).listen(4321,host)
console.log('http://localhost:4321')
