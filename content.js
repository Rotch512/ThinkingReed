const fs = require('fs')
const path = require('path')
const crypto = require('crypto')
const yaml = require('yaml')
const math = require('markdown-it-texmath')
const hljs = require('highlight.js')
hljs.registerLanguage('pseudocode',h=>({
  name:'Pseudocode',case_insensitive:true,
  keywords:'input output init initialize begin end if then else elseif for each from to do while repeat until break continue return function procedure algorithm and or not in true false',
  contains:[h.HASH_COMMENT_MODE,h.C_LINE_COMMENT_MODE,h.QUOTE_STRING_MODE,h.NUMBER_MODE]
}))
hljs.registerLanguage('shell-script',h=>{
  const bash=require('highlight.js/lib/languages/bash')(h)
  bash.aliases=[]
  bash.contains.push({scope:'title',match:/^[ \t]*[\w./-]+(?=[ \t]+[^:\n]|$)/m},
    {scope:'attr',match:/\B--?[a-zA-Z][\w-]*/})
  return bash
})
const mathOptions={strict:false}
const md = require('markdown-it')().use(math, {
  engine: require('katex'), delimiters: 'dollars', katexOptions: mathOptions
})
md.renderer.rules.image=(function(render){
  return (tokens,i,options,env,renderer)=>{
    tokens[i].attrSet('loading','lazy')
    tokens[i].attrSet('decoding','async')
    const image=render(tokens,i,options,env,renderer)
    const alt=md.utils.escapeHtml(tokens[i].attrGet('alt')||'')
    env.figure=(env.figure||0)+1
    return '<span class="paper-figure" role="figure">'+image+'<span class="figure-label"><span>图 '+env.figure+'</span>'+(alt?'　'+alt:'')+'</span></span>'
  }
})(md.renderer.rules.image)
// Keep closing punctuation with the inline object. A word joiner alone
// does not reliably bind an inline-block (e.g. the last KaTeX base).
const closing=/^[，。；：！？、）》〉】〕］｝」』”’…),.;:!?\]]+/u
md.core.ruler.push('punctuation',state=>{
  for(const {children} of state.tokens){
    if(!children)continue
    for(let i=0;i<children.length;i++){
      const t=children[i]
      if(t.type!=='text')continue
      t.content=t.content.replace(/(\S)[ \t　]+(?=[，。；：！？、）》〉】〕］｝」』”’…])/gu,'$1')
      const mark=t.content.trimStart().match(closing)?.[0]
      if(!i||!mark)continue
      let j=i-1
      // Markdown may insert empty text tokens around **...** and links.
      while(j>=0&&(children[j].nesting===-1||children[j].type==='softbreak'||
        children[j].type==='text'&&!children[j].content.trim()))j--
      if(j<0||children[j].type==='hardbreak'||children[j].nesting===1)continue
      const prev=children[j]
      if(mark.charCodeAt(0)<128&&(i-j>1||/^\s/.test(t.content)))continue
      for(let k=j+1;k<i;k++){
        if(children[k].type==='softbreak')children[k].hidden=true
        if(children[k].type==='text')children[k].content=''
      }
      t.content=t.content.trimStart()
      if(prev.type==='text')prev.content=prev.content.trimEnd()
      if(prev.type.startsWith('math_inline')||prev.type==='code_inline'){
        prev.meta={...prev.meta,trailingMark:mark}
        t.meta={...t.meta,skipMark:mark.length}
      }
    }
  }
})
const renderBreak=md.renderer.rules.softbreak
md.renderer.rules.softbreak=(tokens,i,...args)=>tokens[i].hidden?'':renderBreak(tokens,i,...args)
const renderText=md.renderer.rules.text
md.renderer.rules.text=(tokens,i,...args)=>{
  const text=renderText(tokens,i,...args).slice(tokens[i].meta?.skipMark||0)
    .replace(/……|——/g,pair=>pair[0]+'\u2060'+pair[1])
    .replace(/([\p{Script=Han}\p{N}])([）》〉】〕］｝」』”’)][，。；：！？、）》〉】〕］｝」』”’)]*)/gu,'<span class="punct-group">$1$2</span>')
  return i&&closing.test(text)?'\u2060'+text:text
}
for(const name of Object.keys(md.renderer.rules).filter(n=>n.startsWith('math_inline')||n==='code_inline')){
  const render=md.renderer.rules[name]
  md.renderer.rules[name]=(tokens,i,...args)=>{
    const html=render(tokens,i,...args)
    const mark=tokens[i].meta?.trailingMark
    if(!mark)return html
    return '<span class="punct-group">'+html+'<span class="end-mark">'+mark+'</span></span>'
  }
}
// Allow display math immediately after a paragraph, without rewriting fenced code.
md.block.ruler.at('math_block', math.block(math.rules.dollars.block.find(r=>r.name==='math_block')),
  {alt:['paragraph','reference','blockquote','list']})

md.renderer.rules.fence=md.renderer.rules.code_block=(tokens,i)=>{
  const {info,content}=tokens[i]
  const lang=info.trim().split(/\s+/)[0]
  const escape=md.utils.escapeHtml
  const known=lang && hljs.getLanguage(lang)?.name
  const language=/^(bash|sh)$/i.test(lang)?'shell-script':lang
  const html=known?hljs.highlight(content,{language,ignoreIllegals:true}).value:escape(content)
  const count=content.replace(/\n$/,'').split('\n').length
  const numbers=Array.from({length:count},(_,n)=>n+1).join('\n')
  return `<div class="snippet"><div class="code-bar"><span>${escape(known||lang||'纯文本')}</span><button type="button" aria-live="polite">复制代码</button></div><pre><span class="line-nos" aria-hidden="true">${numbers}</span><code class="hljs">${html}</code></pre></div>\n`
}
const kinds={
  definition:'定义',theorem:'定理',proposition:'命题',lemma:'引理',corollary:'推论',
  proof:'证明',example:'示例',remark:'注记',algorithm:'算法'
}
for(const [kind,label] of Object.entries(kinds)){
  md.use(require('markdown-it-container'),kind,{
    validate:params=>params.trim().split(/\s+/)[0]===kind,
    render(tokens,i){
      const t=tokens[i]
      if(t.nesting===1){
        const title=t.info.trim().slice(kind.length).trim()
        return `<section class="statement ${kind}"><div class="statement-title">${label}${title?' '+md.renderInline(title):''}</div>\n`
      }
      let j=i-1
      while(j>=0&&tokens[j].nesting===-1)j--
      const last=tokens[j]
      const marked=/(?:□|∎|\\(?:square|Box|blacksquare))\s*(?:\\end\{[^}]+\}\s*)*\$*\s*$/.test(last?.content||'')
      return (kind==='proof'&&!marked?'<div class="qed" aria-label="证毕">□</div>':'')+'</section>\n'
    }
  })
}

function config(file) {
  if (!fs.existsSync(file)) return {}
  try {
    const data = yaml.parse(fs.readFileSync(file,'utf8')) ?? {}
    if (typeof data !== 'object' || Array.isArray(data)) throw Error('需要 YAML 键值对')
    return data
  } catch (e) { throw Error(file+' — '+e.message) }
}
const hash = s => crypto.createHash('sha256').update(s).digest('hex').slice(0,20)
const plain = token => token.children.map(t=>t.content).join('').trim()
function paper(folder, assets, preview, repository) {
  const dir = path.join('papers',folder)
  const file = path.join(dir,'main.md')
  if (!fs.existsSync(file)) return
  const cfg = config(path.join(dir,'config.yaml'))
  if (cfg.draft === true && !preview) return
  if (cfg.tags != null && !Array.isArray(cfg.tags)) throw Error(dir+'/config.yaml 的 tags 应为列表')
  const id = hash(folder)
  function asset(src) {
    if (!src) return
    const rel = path.posix.normalize(src.replaceAll('\\','/'))
    if(!rel.startsWith('src/') || !/\.(png|jpe?g|gif|webp|avif|svg)$/i.test(rel)) return
    const input = path.join(dir,rel)
    if (!fs.existsSync(input) || !fs.statSync(input).isFile()) return
    if(!fs.realpathSync(input).startsWith(fs.realpathSync(dir)+path.sep)) return
    const out = 'img-'+hash(id+rel)+path.extname(rel).toLowerCase()
    assets.set(out,input)
    return out
  }
  const tokens = md.parse(fs.readFileSync(file,'utf8'),{})
  const heading = tokens.findIndex(t=>t.type==='heading_open' && t.tag==='h1' && !t.level)
  const fallback = heading<0 ? '' : plain(tokens[heading+1])
  const title = String(cfg.title||'').trim() || fallback || '未命名文章'
  if (heading===0 && (!cfg.title || title===fallback)) tokens.splice(0,3)
  const toc = []
  const text = []
  tokens.forEach((token,i)=>{
    if(token.type==='heading_open'){
      const anchor='s'+toc.length
      token.attrSet('id',anchor)
      toc.push({anchor,level:Number(token.tag[1]),title:plain(tokens[i+1])})
    }
    if(token.type==='inline') text.push(plain(token))
    if(['fence','code_block','math_block'].includes(token.type)) text.push(token.content)
    for(const t of token.children||[]){
      if(t.type!=='image' && t.type!=='link_open') continue
      const attr=t.type==='image'?'src':'href'
      const url=t.attrGet(attr)
      if(!url || /^(?:[a-z]+:|\/|#)/i.test(url)) continue
      let decoded
      const [,pathname,suffix]=url.match(/^([^?#]*)(.*)$/)
      try {decoded=decodeURIComponent(pathname)} catch {continue}
      const result=asset(decoded)
      if(result) t.attrSet(attr,result+suffix)
      else if(repository&&attr==='href'){
        const rel=path.posix.normalize(decoded.replaceAll('\\','/'))
        if(!rel.startsWith('src/')||rel.includes('\0'))continue
        const input=path.join(dir,rel)
        if(!fs.statSync(input,{throwIfNoEntry:false})?.isFile()||
          !fs.realpathSync(input).startsWith(fs.realpathSync(dir)+path.sep))continue
        const target=[folder,...rel.split('/')].map(encodeURIComponent).join('/')
        t.attrSet(attr,repository.replace(/\/$/,'')+'/blob/main/papers/'+target+suffix)
      }
    }
  })
  const words=text.join(' ').match(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]|[\p{Script=Latin}\d]+|\p{L}/gu)
  const column=String(cfg.column||'').trim()
  const order=cfg.order ?? Number.MAX_SAFE_INTEGER
  if(!Number.isFinite(order)) throw Error(dir+'/config.yaml 的 order 应为数字')
  return {title,toc,column,order,columnUrl:column?'column-'+hash(column)+'.html':'',
    draft:cfg.draft,pinned:cfg.pinned,url:'post-'+id+'.html',body:md.renderer.render(tokens,md.options,{}),
    author:cfg.author,published:cfg.published,license:cfg.license,tone:parseInt(hash(column).slice(5,9),16)%6,
    subtitle:cfg.subtitle,description:cfg.description,tags:cfg.tags||[],
    date:String(cfg.created||''),updated:cfg.updated,coverFocus:cfg.coverFocus||'center',cover:asset(cfg.cover)||'cover.jpg',
    minutes:Math.max(1,Math.ceil((words?.length||0)/300))}
}
function scan(preview=false){
  const assets=new Map()
  const site=config('site.yaml')
  fs.mkdirSync('papers',{recursive:true})
  const posts=fs.readdirSync('papers',{withFileTypes:true}).filter(d=>d.isDirectory())
    .map(d=>{
      mathOptions.macros={...site.mathMacros}
      return paper(d.name,assets,preview,site.repository)
    }).filter(Boolean)
    .sort((a,b)=>b.date.localeCompare(a.date)||a.title.localeCompare(b.title,'zh'))
  return {posts,assets,site}
}
function warnings(source){
  const lines=source.replace(/\r\n?/g,'\n').split('\n')
  const tokens=md.parse(source,{})
  const issues=[],titles=new Map(),macros={...config('site.yaml').mathMacros}
  const skip=new Set(),containers=[],environments=[]
  let previous=0
  const warn=(line,message)=>issues.push({line:line+1,message})
  function formula(text,line,displayMode){
    try{
      require('katex').renderToString(text,{macros,strict:false,throwOnError:true,displayMode})
    }catch(err){
      const offset=Number.isInteger(err.position)?text.slice(0,err.position).split('\n').length-1:0
      const command=err.message.match(/Undefined control sequence: (\\[a-zA-Z]+)/)
      warn(line+offset,command?'未知数学命令 '+command[1]:'公式解析失败 · '+err.message.replace(/^KaTeX parse error: /,'').slice(0,120))
    }
  }
  for(const [i,t] of tokens.entries()){
    if(!t.map)continue
    const [start,end]=t.map
    if(t.type==='heading_open'){
      const level=Number(t.tag.slice(1)),title=tokens[i+1].content.trim()
      if(previous&&level>previous+1)warn(start,'标题层级从 H'+previous+' 跳至 H'+level)
      if(titles.has(title))warn(start,'标题与第 '+titles.get(title)+' 行重复')
      else titles.set(title,start+1)
      previous=level
    }
    if(t.type==='fence'&&(end<=start+1||!new RegExp('^'+t.markup[0]+'{'+t.markup.length+',}$').test(lines[end-1].replace(/^[>\s]+/,'').trimEnd())))
      warn(start,'代码块未闭合')
    if(['fence','code_block'].includes(t.type))for(let j=start;j<end;j++)skip.add(j)
    if(t.type.startsWith('math_block')){
      const first=lines[start].split('$$').slice(1).join('$$')
      formula(t.content,start+(!first.trim()&&!t.content.startsWith('\n')?1:0),true)
    }
    if(t.type!=='inline')continue
    let row=start
    for(const child of t.children){
      if(child.type.startsWith('math_inline'))formula(child.content,row,child.type!=='math_inline')
      if(child.type==='text'&&child.content.includes('$$')&&lines[row]?.includes('$$')&&!lines[row].includes('\\$'))
        warn(row,'行间公式分隔符 $$ 未配对')
      if(child.type==='softbreak'||child.type==='hardbreak')row++
      else row+=child.content.split('\n').length-1
    }
    if(t.children.some(c=>c.type==='text'&&c.content.includes('$'))){
      for(let j=start;j<end;j++){
        const raw=lines[j].replace(/(\x60+).*?\1|\\\$|\$\$/g,'')
        if((raw.match(/\$/g)||[]).length%2&&/\$\S/.test(raw))warn(j,'行内公式分隔符 $ 可能未配对')
      }
    }
  }
  lines.forEach((line,i)=>{
    if(skip.has(i))return
    const raw=line.replace(/(\x60+).*?\1/g,'')
    const fence=raw.match(/^[>\s]*(:{3,})\s*(\w+)?/)
    if(fence){
      const [,marker,kind]=fence
      if(kind&&Object.hasOwn(kinds,kind))containers.push({kind,i,width:marker.length})
      else if(!kind&&marker.length>=containers.at(-1)?.width)containers.pop()
    }
    for(const [,action,kind] of raw.matchAll(/\\(begin|end)\{([^}]+)\}/g)){
      if(action==='begin')environments.push({kind,i})
      else if(environments.at(-1)?.kind===kind)environments.pop()
      else warn(i,'未找到匹配的 \\begin{'+kind+'}')
    }
  })
  for(const {kind,i} of [...containers,...environments])warn(i,'数学环境 '+kind+' 未闭合')
  return issues.sort((a,b)=>a.line-b.line)
}
module.exports={scan,warnings,escape:s=>md.utils.escapeHtml(String(s??''))}


