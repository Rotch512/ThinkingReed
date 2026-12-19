const fs=require('fs'),path=require('path'),crypto=require('crypto')
const yaml=require('yaml'),md=require('markdown-it')()
const hash=s=>crypto.createHash('sha256').update(s).digest('hex')
const read=f=>fs.existsSync(f)?fs.readFileSync(f,'utf8'):''
const image=/\.(png|jpe?g|gif|webp|avif|svg)$/i
function titleOf(text){
  const t=md.parse(text,{})
  const i=t.findIndex(x=>x.type==='heading_open'&&x.tag==='h1'&&!x.level)
  return i<0?'':t[i+1].children.map(x=>x.content).join('').trim()
}
const licenses=new Map()
for(const code of ['BY','BY-SA','BY-ND','BY-NC','BY-NC-SA','BY-NC-ND']){
  const terms=code.split('-')
  const names={BY:'署名',NC:'非商业性使用',SA:'相同方式共享',ND:'禁止演绎'}
  const uses=terms.includes('ND')?'转载或引用':'转载、引用或改编'
  const rules=['如需'+uses+'本文，请注明原作者、原文链接及许可协议。']
  if(terms.includes('ND'))rules.push('不得分享改编作品。')
  else rules.push(terms.includes('SA')?'改编时须注明修改内容，并遵循相同或兼容的许可协议。':'改编时须注明修改内容。')
  if(terms.includes('NC'))rules.push('未经另行授权，不得用于商业目的。')
  licenses.set('CC '+code+' 4.0',{
    name:terms.map(key=>names[key]).join(' · '),
    url:'https://creativecommons.org/licenses/'+code.toLowerCase()+'/4.0/deed.zh-hans',
    rules:rules.join('')
  })
}
licenses.set('All Rights Reserved',{name:'保留所有权利',rules:'除法律另有规定外，转载或改编前请先取得作者许可。'})
function defaultLicense(site){
  const key=site.license||'All Rights Reserved'
  if(!licenses.has(key))throw Error('site.yaml 的 license 无效')
  return key
}
function normalize(raw,file){
  if(typeof raw!=='object'||Array.isArray(raw))throw Error('配置需要 YAML 键值对')
  const site=yaml.parse(read('site.yaml'))||{}
  const field=k=>String(raw[k]??'').trim()
  const column=field('column')
  const cfg={
    title:field('title')||titleOf(read(file)),subtitle:field('subtitle'),
    author:field('author')||site.author||site.name||'',
    created:field('created')||field('date')||new Intl.DateTimeFormat('sv-SE').format(fs.statSync(file).birthtime),
    published:field('published'),updated:field('updated'),column,order:column&&field('order')?Number(raw.order):null,
    tags:raw.tags??[],description:field('description'),cover:field('cover').replaceAll('\\','/'),
    coverFocus:field('coverFocus')||'center',
    license:field('license')||defaultLicense(site),
    draft:raw.draft??false,pinned:raw.pinned??false
  }
  for(const d of [cfg.created,cfg.published,cfg.updated].filter(Boolean)){
    if(!/^\d{4}-\d\d-\d\d$/.test(d)||isNaN(Date.parse(d))||new Date(d).toISOString().slice(0,10)!==d) throw Error('日期格式应为 YYYY-MM-DD')
  }
  if(cfg.order!==null&&(!Number.isSafeInteger(cfg.order)||cfg.order<0)) throw Error('编号必须是非负整数')
  if(!Array.isArray(cfg.tags)||cfg.tags.some(t=>typeof t!=='string')) throw Error('标签应为文字列表')
  cfg.tags=unique(cfg.tags)
  if([cfg.draft,cfg.pinned].some(v=>typeof v!=='boolean')) throw Error('草稿和置顶必须为布尔值')
  if(!["center","top","bottom","left","right","left top","right top","left bottom","right bottom"].includes(cfg.coverFocus))throw Error('封面焦点无效')
  if(!licenses.has(cfg.license))throw Error('不支持的许可协议 '+cfg.license)
  if(cfg.cover&&(!cfg.cover.startsWith('src/')||cfg.cover.split('/').includes('..')||!image.test(cfg.cover))) throw Error('封面必须是 src 下的图片')
  for(const key of Object.keys(raw)) if(!Object.hasOwn(cfg,key)&&!['date','modified'].includes(key)) throw Error('未知配置字段 '+key)
  return cfg
}
function next(list,column){
  return column?1+Math.max(0,...list.filter(p=>p.cfg.column===column).map(p=>p.cfg.order||0)):null
}
function writeConfig(dir,cfg){
  const file=path.join(dir,'config.yaml')
  const s=Object.entries(cfg).map(([k,v])=>(['created','column','description','draft'].includes(k)?'\n':'')+k+': '+JSON.stringify(v)).join('\n')+'\n'
  if(read(file)!==s){
    const tmp=file+'.'+crypto.randomUUID()+'.tmp'
    fs.writeFileSync(tmp,s,{flag:'wx'})
    fs.renameSync(tmp,file)
  }
  return hash(s)
}
function catalog(){
  fs.mkdirSync('papers',{recursive:true})
  const list=[]
  for(const d of fs.readdirSync('papers',{withFileTypes:true})){
    if(!d.isDirectory())continue
    const dir=path.join('papers',d.name),file=path.join(dir,'main.md')
    if(!fs.existsSync(file))continue
    try{
      const cfg=normalize(yaml.parse(read(path.join(dir,'config.yaml')))??{},file)
      list.push({id:d.name,cfg,url:'post-'+hash(d.name).slice(0,20)+'.html'})
    }catch(e){throw Error(dir+'/config.yaml — '+e.message)}
  }
  for(const column of new Set(list.map(p=>p.cfg.column).filter(Boolean))){
    group(list,column).forEach((p,i)=>p.cfg.order=i+1)
  }
  for(const p of list){
    const dir=path.join('papers',p.id)
    p.version=hash(writeConfig(dir,p.cfg)+read(path.join(dir,'main.md')))
  }
  return list
}
function images(dir,base=''){
  if(!dir||!fs.existsSync(dir))return []
  return fs.readdirSync(path.join(dir,base),{withFileTypes:true}).flatMap(d=>{
    const rel=base+d.name
    if(d.isDirectory())return images(dir,rel+'/')
    return d.isFile()&&image.test(rel)?['src/'+rel]:[]
  })
}
function rewrite(text,files){
  const skip=new Set()
  for(const t of md.parse(text,{})) if(['fence','code_block'].includes(t.type))
    for(let i=t.map[0];i<t.map[1];i++)skip.add(i)
  const missing=new Set()
  let line=0
  function convert(raw){
    let ref=raw.trim().replace(/^<|>$/g,'').replaceAll('\\','/')
    if(/^(https?:|data:|\/\/)/i.test(ref)||!image.test(ref))return raw
    try{ref=decodeURIComponent(ref)}catch{}
    const lower=ref.toLowerCase()
    const exact=files.find(f=>lower===f.toLowerCase()||lower.endsWith('/'+f.toLowerCase()))
    const matches=files.filter(f=>path.posix.basename(f).toLowerCase()===path.posix.basename(lower))
    const file=exact||(matches.length===1&&matches[0])
    if(!file){missing.add('第 '+line+' 行 · '+ref);return raw}
    return file.split('/').map(encodeURIComponent).join('/')
  }
  const result=text.split('\n').map((row,i)=>{
    line=i+1
    return skip.has(i)?row:row.replace(/\x60+[^\x60]*\x60+|(!?\[[^\]]*\]\()(<[^>]+>|[^)\n]+?)(\s+["'][^"']*["'])?\)/g,
      (all,start,ref,end)=>start?start+convert(ref)+(end||'')+')':all)
      .replace(/^(\s*\[[^\]]+\]:\s*)(\S+)/,(_,a,b)=>a+convert(b))
  }).join('\n')
  for(const token of md.parse(result,{})){
    for(const child of token.children||[]){
      if(child.type!=='image')continue
      let src=child.attrGet('src')||''
      if(/^(https?:|data:|\/\/)/i.test(src))continue
      try{src=decodeURIComponent(src)}catch{}
      if(!files.includes(src))missing.add('第 '+((token.map?.[0]||0)+1)+' 行 · '+(src||'图片路径为空'))
    }
  }
  if(missing.size)throw Error('图片缺失或重名：'+[...missing].join('、'))
  return result
}
function unique(values){
  const seen=new Set()
  return values.map(t=>t.trim()).filter(t=>{
    const key=t.toLowerCase()
    if(!t||seen.has(key))return false
    seen.add(key);return true
  })
}
const registry='papers/.columns.json'
function extras(){return JSON.parse(read(registry)||'[]')}
function columns(list){return [...new Set([...extras(),...list.map(p=>p.cfg.column).filter(Boolean)])]}
function state(){
  const list=catalog().map(p=>({...p,files:images(path.join('papers',p.id,'src'))}))
  const names=columns(list)
  return {list,names,revision:hash(JSON.stringify([list,names]))}
}
function group(list,column){
  return list.filter(p=>p.cfg.column===column).sort((a,b)=>(a.cfg.order??Infinity)-(b.cfg.order??Infinity)||a.cfg.created.localeCompare(b.cfg.created))
}
function uploadPath(rel){
  if(typeof rel!=='string'||!rel.startsWith('src/')||
    rel.split('/').some(s=>!s||/^\.git$|[. ]$|[\\:*?"<>|\x00-\x1f]|^(con|prn|aux|nul|com\d|lpt\d)(\.|$)/i.test(s)))throw Error('资源路径无效：'+rel)
  return rel
}
function save(data,uploads=[]){
  const list=catalog(),id=data.id.trim()
  const current=list.find(p=>p.id===id)
  if(data.version){
    if(!current||current.version!==data.version)throw Error('配置已变更，请刷新管理页')
  }else{
    if(!/^[\p{L}\d_-]+$/u.test(id)||/^(con|prn|aux|nul|com\d|lpt\d)$/i.test(id)) throw Error('管理编号请使用文字、数字、下划线或短横线')
    if(current||fs.existsSync(path.join('papers',id)))throw Error('该管理编号已存在')
    if(!data.text?.trim())throw Error('请选择非空 Markdown 文件')
  }
  const dir=path.join('papers',id)
  const files=current?images(path.join(dir,'src')):[]
  const cfg=normalize({...data.cfg,title:data.cfg.title||(!current?titleOf(data.text):''),created:data.cfg.created||(!current?today():'')},path.join(dir,'main.md'))
  cfg.order=cfg.column&&current?.cfg.column===cfg.column?current.cfg.order:next(list,cfg.column)
  const additions=[],seen=new Set()
  if(uploads.length!==(data.paths?.length||0))throw Error('上传文件不完整，请重新选择')
  for(const [i,buffer] of uploads.entries()){
    const rel=uploadPath(data.paths[i])
    const key=rel.toLowerCase(),existing=files.find(f=>f.toLowerCase()===key)
    if(seen.has(key)||existing&&existing!==rel)throw Error('文件重名或大小写不一致：'+rel)
    seen.add(key)
    if(!existing&&image.test(rel))files.push(rel)
    additions.push([rel,buffer])
  }
  if(cfg.cover&&!files.includes(cfg.cover))throw Error('请选择有效封面')
  const replace=!current||!!data.text
  const text=replace?rewrite(cleanMarkdown(data.text),files):''
  if(replace&&!text.trim())throw Error('正文不能为空')
  if(replace){
    const warnings=require('./content').warnings(data.text)
    const confirmation=hash(JSON.stringify([data.text,warnings]))
    if(warnings.length&&data.confirmWarnings!==confirmation)
      throw Object.assign(Error('请确认格式警告'),{warnings,confirmation})
  }
  const target=current?dir:fs.mkdtempSync('.staging-')
  const undo=[]
  function put(file,bytes){
    if(fs.lstatSync(file,{throwIfNoEntry:false})?.isSymbolicLink())throw Error('不支持链接文件')
    const original=fs.existsSync(file)?fs.readFileSync(file):null
    const tmp=file+'.'+crypto.randomUUID()+'.tmp'
    try{
      fs.writeFileSync(tmp,bytes,{flag:'wx'})
      fs.renameSync(tmp,file)
    }finally{if(fs.existsSync(tmp))fs.unlinkSync(tmp)}
    undo.push(()=>original===null?fs.unlinkSync(file):fs.writeFileSync(file,original))
  }
  try{
    const src=path.join(target,'src')
    if(fs.lstatSync(src,{throwIfNoEntry:false})?.isSymbolicLink())throw Error('资源目录不能是链接')
    fs.mkdirSync(src,{recursive:true})
    for(const [rel,buffer] of additions){
      const out=path.join(target,rel)
      let parent=src
      for(const segment of rel.split('/').slice(1,-1)){
        parent=path.join(parent,segment)
        if(fs.lstatSync(parent,{throwIfNoEntry:false})?.isSymbolicLink())throw Error('资源目录不能是链接')
        if(!fs.existsSync(parent))fs.mkdirSync(parent)
      }
      put(out,buffer)
    }
    if(replace)put(path.join(target,'main.md'),text)
    writeConfig(target,cfg)
    if(!current)fs.renameSync(target,dir)
  }catch(e){
    if(current)for(const restore of undo.reverse())restore()
    else fs.rmSync(target,{recursive:true,force:true})
    throw e
  }
  return id
}
function today(){return new Intl.DateTimeFormat('sv-SE').format(new Date())}
const legacy=/^<div align="right"><font [^\n]*?Author: ([^<]+)<br>Date: ([\d-]+)(?:<br>Update: ([\d-]+))?<\/font><\/div>\r?$/m
function cleanMarkdown(text){
  return text.replace(legacy,'').replace(/^\[TOC\]\r?$/im,'')
}
function inspect(text){
  const header=text.match(legacy)
  return {title:titleOf(text),author:header?.[1],created:header?.[2]||today(),updated:header?.[3]||'',estimated:!header?.[2]}
}
function change(d,s,files){
  const {list,names}=s
  if(d.revision!==s.revision)throw Error('数据已在其他窗口变更，请刷新后重试')
  if(d.action==='save')return save(d,files)
  if(d.action==='delete'){
    const post=list.find(p=>p.id===d.id)
    if(!post||post.version!==d.version||d.confirm!==post.id)throw Error('删除确认不匹配')
    const target=fs.realpathSync(path.join('papers',post.id))
    if(path.dirname(target)!==fs.realpathSync('papers'))throw Error('文章路径无效')
    fs.rmSync(target,{recursive:true})
    return
  }
  const name=d.name?.trim(),to=d.to?.trim()
  if(d.action==='sort'){
    const members=group(list,name)
    if(!name||!members.length||members.length!==d.ids.length||new Set(d.ids).size!==members.length||members.some(p=>!d.ids.includes(p.id)))throw Error('排序列表不完整')
    for(const p of members)p.cfg.order=d.ids.indexOf(p.id)+1
  }else if(['addColumn','renameColumn'].includes(d.action)){
    if(!to||names.includes(to))throw Error('专栏名为空或已存在')
    if(d.action==='renameColumn'){
      if(!names.includes(name))throw Error('未找到专栏')
      for(const p of list)if(p.cfg.column===name)p.cfg.column=to
    }
    fs.writeFileSync(registry,JSON.stringify([...new Set([...extras().filter(v=>d.action==='addColumn'||v!==name),to])],null,2))
  }else if(d.action==='tag'){
    const known=list.flatMap(p=>p.cfg.tags)
    if(!to||!known.includes(name))throw Error('标签名无效')
    for(const p of list)p.cfg.tags=unique(p.cfg.tags.map(v=>v===name?to:v))
  }else throw Error('操作无效')
  for(const p of list)writeConfig(path.join('papers',p.id),p.cfg)
}
function parseForm(req){
  return new Promise((resolve,reject)=>{
    const parser=require('busboy')({headers:req.headers,limits:{files:1000,fields:1,fieldSize:16*1024*1024}})
    const files=[]
    let raw='',total=0
    parser.on('field',(name,value,info)=>{if(info.valueTruncated)reject(Error('文档过大'));raw=value})
    parser.on('file',(name,file)=>{
      const index=files.length,parts=[]
      files.push(null)
      file.on('data',b=>{
        total+=b.length
        if(total>256*1024*1024)reject(Error('单次上传超过 256 MB'))
        else parts.push(b)
      })
      file.on('end',()=>{files[index]=Buffer.concat(parts)})
      file.on('error',reject)
    })
    parser.on('filesLimit',()=>reject(Error('单次上传超过 1000 个文件')))
    parser.on('error',reject)
    parser.on('close',()=>resolve({raw,files}))
    req.pipe(parser)
  })
}
function thumbnail(req,res){
  const params=new URL(req.url,'http://localhost').searchParams
  const id=params.get('id'),rel=uploadPath(params.get('path'))
  if(!image.test(rel))throw Error('仅允许预览图片')
  if(!fs.readdirSync('papers',{withFileTypes:true}).some(d=>d.isDirectory()&&d.name===id))throw Error('文章不存在')
  const dir=fs.realpathSync(path.join('papers',id)),file=fs.realpathSync(path.join(dir,rel))
  if(!file.startsWith(dir+path.sep))throw Error('图片路径无效')
  const ext=path.extname(file).slice(1).toLowerCase()
  res.setHeader('Content-Security-Policy',"sandbox; default-src 'none'; style-src 'unsafe-inline'")
  res.setHeader('Content-Type','image/'+({svg:'svg+xml',jpg:'jpeg'}[ext]||ext))
  res.end(fs.readFileSync(file))
}
async function handle(req,res,rebuild){
  const send=(type,text)=>{res.setHeader('Content-Type',type+'; charset=utf-8');res.end(text)}
  try{
    if(req.method==='GET'){
      if(req.url.startsWith('/manage?image'))return thumbnail(req,res)
      const site=yaml.parse(read('site.yaml'))||{}
      const options=[...licenses].map(([key,info])=>'<option value="'+key+'">'+key+' · '+info.name+'</option>').join('')
      const view=read(path.join(__dirname,'manage.html')).replace('LICENSE_OPTIONS',options)
        .replace('SUN_ICON',require('./icons')('sun')).replace('MOON_ICON',require('./icons')('moon'))
        .replace('TAG_HUE_FUNCTION',()=>require('./tag-hue').toString())
        .replace('BRAND_MARK',()=>require('./brand')(site)).replace('DEFAULT_LICENSE',defaultLicense(site))
        .replace('DEFAULT_AUTHOR',()=>md.utils.escapeHtml(site.author||site.name||''))
      return send('text/html',view)
    }
    if(req.method!=='POST'||req.headers.origin!=='http://'+req.headers.host||req.headers['x-blog-manager']!=='1')throw Error('无效请求')
    const {raw,files}=await parseForm(req)
    const d=JSON.parse(raw)
    if(d.action==='analytics'){
      const site=yaml.parse(read('site.yaml'))
      return send('application/json',JSON.stringify(await require('./analytics')(d,new URL(site.url).hostname)))
    }
    if(d.action==='summary')return send('application/json',JSON.stringify(await require('./publish').summary()))
    if(d.action==='publish'||d.action==='status'){
      const publisher=require('./publish')
      const result=d.action==='publish'?await publisher.publish(d):await publisher.status(d.sha)
      return send('application/json',JSON.stringify(result))
    }
    if(require('./publish').busy&& !['list','inspect'].includes(d.action))throw Error('正在发布，请稍后再保存')
    if(d.action==='versions'||d.action==='editNotes'){
      const versions=require('./versions')
      const list=d.action==='versions'?versions.read():versions.edit(d)
      return send('application/json',JSON.stringify(list))
    }
    if(d.action==='inspect')return send('application/json',JSON.stringify(inspect(d.text)))
    const before=state()
    if(d.action==='list')return send('application/json',JSON.stringify(before))
    change(d,before,files)
    const error=rebuild()
    if(error)throw Error('已保存，预览生成失败：'+error)
    send('application/json',JSON.stringify(state()))
  }catch(e){res.statusCode=400;send('application/json',JSON.stringify({error:e.message,warnings:e.warnings,confirmation:e.confirmation}))}
}
module.exports={licenses,catalog,handle,save,rewrite}

if(require.main===module){
  process.chdir(__dirname)
  const url='http://localhost:4321/manage'
  function open(){
    console.log(url)
    require('child_process').execFile('powershell.exe',['-NoProfile','-Command',"Start-Process 'http://localhost:4321/manage'"],{windowsHide:true})
  }
  require('http').get(url,res=>{
    res.resume()
    if(res.statusCode===200)open()
    else console.error('端口 4321 已被占用')
  }).on('error',()=>{
    require('./server')
    setTimeout(open,450)
  })
}

