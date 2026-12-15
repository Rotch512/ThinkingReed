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
  return (tokens,i,...args)=>{
    tokens[i].attrSet('loading','lazy')
    tokens[i].attrSet('decoding','async')
    return render(tokens,i,...args)
  }
})(md.renderer.rules.image)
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
  proof:'证明',example:'例题',remark:'注记',algorithm:'算法'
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
function paper(folder, assets, preview) {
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
      try {decoded=decodeURIComponent(url)} catch {continue}
      const result=asset(decoded)
      if(result) t.attrSet(attr,result)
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
      return paper(d.name,assets,preview)
    }).filter(Boolean)
    .sort((a,b)=>b.date.localeCompare(a.date)||a.title.localeCompare(b.title,'zh'))
  return {posts,assets,site}
}
module.exports={scan,escape:s=>md.utils.escapeHtml(String(s??''))}


