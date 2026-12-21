const fs=require('fs')
const {scan,escape:e}=require('./content')
const icon=require('./icons')
const tagHue=require('./tag-hue')

function dateLabel(p){
  return e(p.date)
}
function info(p){
  return [p.author && e(p.author),p.date && icon('calendar')+dateLabel(p),
    icon('clock')+'约 '+p.minutes+' 分钟'].filter(Boolean).join('<i></i>')
}
function label(p){
  return (p.draft?'【草稿】':'')+(p.pinned?'【置顶】':'')+p.title
}
function tagLinks(tags){
  if(!tags.length)return ''
  return '<div class="post-tags">'+tags.map(tag=>`<a href="${tagUrl(tag)}" style="--hue:${tagHue(tag)}"># ${e(tag)}</a>`).join('')+'</div>'
}
function lead(p,latest){
  return `<div class="hero"><span class="hero-label">${latest?'最新文章':'置顶文章'}</span>
    <img src="${p.cover}" alt="" style="object-position:${e(p.coverFocus)}"><div class="intro">
    <small>${e(p.column)}</small><h2><a href="${p.url}">${e(label(p))}</a></h2>
    ${tagLinks(p.tags)}
    <div class="en">${e(p.subtitle)}</div><div class="meta">${info(p)}</div>
    <p>${e(p.description)}</p><b>阅读全文 ${icon('arrow')}</b></div></div>`
}
function rows(posts,showColumn=false){
  return posts.map(p=>`<div class="row"><small>${dateLabel(p)}</small>
    <a class="row-title" href="${p.url}">${showColumn&&p.column?'<span class="prefix">'+e(p.column)+'：</span>':''}${e(label(p))}</a>
    ${tagLinks(p.tags)}${icon('up')}</div>`).join('')
}
function timeline(posts,all){
  const years=new Map()
  for(const p of posts){
    const year=p.date.slice(0,4)||'未注明日期'
    if(!years.has(year)) years.set(year,[])
    years.get(year).push(p)
  }
  return [...years].map(([year,list])=>`<h3>${e(year)} <small>${all.filter(p=>p.date.startsWith(year)).length} 篇</small></h3>${rows(list,true)}`).join('')||'<p>暂无文章</p>'
}
function size(value,fallback){
  return Number.isSafeInteger(value)&&value>0?value:fallback
}
function pageUrl(base,n){
  return n===1?base:base.replace('.html','-page-'+n+'.html')
}
function paginate(page,base,title,items,perPage,render,count=items.length+' 篇文章'){
  const total=Math.max(1,Math.ceil(items.length/perPage))
  for(let n=1;n<=total;n++){
    const href=i=>pageUrl(base,i)
    const nums=[...new Set([1,n-1,n,n+1,total])].filter(i=>i>0&&i<=total).sort((a,b)=>a-b)
    const numbers=nums.map((i,j)=>(j&&i-nums[j-1]>1?'<span>…</span>':'')+
      (i===n?`<strong aria-current="page">${i}</strong>`:`<a href="${href(i)}">${i}</a>`)).join('')
    const pager=total===1?'':`<div class="pager" role="navigation" aria-label="翻页">
      ${n>1?`<a rel="prev" href="${href(n-1)}">← 上一页</a>`:'<span>← 上一页</span>'}
      ${numbers}
      ${n<total?`<a rel="next" href="${href(n+1)}">下一页 →</a>`:'<span>下一页 →</span>'}
    </div>`
    page(href(n),title,render(items.slice((n-1)*perPage,n*perPage))+pager,null,count)
  }
}
function columns(posts,page,settings={}){
  const perPage=size(settings.columns,6)
  const groups=new Map()
  const loose=[]
  for(const p of posts){
    if(!p.column){loose.push(p);continue}
    if(!groups.has(p.column)) groups.set(p.column,[])
    groups.get(p.column).push(p)
  }
  function collection(name,list,url,i){
    const back=pageUrl('columns.html',Math.floor(i/perPage)+1)
    paginate(page,url,name,list,size(settings.columnPosts,10),part=>'<a class="back" href="'+back+'">← 全部专栏</a>'+rows(part))
    return `<a class="collection" href="${url}" data-tone="${list[0].tone}">
      <strong>${e(name)}</strong><div>${list.length} 篇文章 ${icon('arrow')}</div></a>`
  }
  const cards=[...groups].map(([name,list],i)=>{
    list.sort((a,b)=>a.order-b.order||a.date.localeCompare(b.date))
    list.forEach((p,j)=>{
      p.adjacent=[list[j-1],list[j+1]].map((neighbor,k)=>neighbor?
        '<a rel="'+(k?'next':'prev')+'" href="'+neighbor.url+'"><small>'+(k?'下一篇 →':'← 上一篇')+'</small>'+e(neighbor.title)+'</a>':'').join('')
    })
    return collection(name,list,list[0].columnUrl,i)
  })
  // scan() already orders posts by creation date, newest first.
  const shelf=loose.length?cards.concat(collection('散篇杂记',loose,'column-misc.html',cards.length)):cards
  paginate(page,'columns.html','专栏',shelf,perPage,part=>part.length?'<section class="shelf">'+part.join('')+'</section>':'<p>暂无专栏</p>',cards.length+' 个专栏')
  return cards
}

function profile(p,assets){
  if(!p)return ''
  let avatar=''
  if(p.avatar==='default')avatar='<div class="portrait" aria-hidden="true">'+icon('about')+'</div>'
  else if(p.avatar){
    const ext=require('path').extname(p.avatar).toLowerCase()
    if(!/^\.(png|jpe?g|webp|gif|avif|svg)$/.test(ext))throw Error('头像格式不支持')
    const file='img-'+require('crypto').createHash('sha256').update(fs.readFileSync(p.avatar)).digest('hex').slice(0,20)+ext
    assets.set(file,p.avatar)
    avatar=`<img class="portrait" src="${file}" alt="">`
  }
  const affiliation=[p.institution,p.role].filter(Boolean).map(e).join(' · ')
  const interests=(p.interests||[]).filter(Boolean).map(e).join('、')
  const links=[
    '<a href="/rss.xml">'+icon('rss')+'RSS</a>',
    /^https:\/\/github\.com\//i.test(p.github)?`<a href="${e(p.github)}">${icon('github')}GitHub</a>`:'',
    p.email?`<a href="mailto:${e(p.email)}">${icon('mail')}${e(p.email)}</a>`:''
  ].join('')
  return `<section class="profile" aria-label="个人介绍">${avatar}
    <div class="identity">${p.name?'<h2>'+e(p.name)+'</h2>':''}${p.motto?'<q>'+e(p.motto)+'</q>':''}</div>
    <div class="details">
    ${affiliation?'<p>'+affiliation+'</p>':''}
    ${interests?'<p><span>研究方向</span>'+interests+'</p>':''}
    ${p.bio?'<p><span>介绍</span>'+e(p.bio)+'</p>':''}
    ${links?'<div class="contacts">'+links+'</div>':''}</div></section>`
}
function home(posts,cards,settings={}){
  if(!posts.length)return '<p>暂无文章</p>'
  const feature=posts.find(p=>p.pinned)||posts[0]
  const recent=posts.filter(p=>p!==feature).slice(0,settings.recent??3)
  const picks=cards.slice(0,settings.columns??3)
  function heading(name,url,link){
    return `<h3 class="section-title">${name}<a href="${url}">${link} ${icon('arrow')}</a></h3>`
  }
  return lead(feature,feature===posts[0])
    +(recent.length?heading('近期文章','archive.html','全部文章')+rows(recent):'')
    +(picks.length?heading('近期专栏','columns.html','全部专栏')+'<section class="shelf picks">'+picks.join('')+'</section>':'')
}
function copyright(p){
  const info=require('./manager').licenses.get(p.license)
  const link=`<a rel="license" href="${info.url}">${e(p.license)}</a>`
  return `<footer class="copyright"><strong>版权声明</strong>
    <p>© ${p.published?e(p.published.slice(0,4))+' ':''}${e(p.author)} · ${link}</p>
    <p>${e(info.rules)}</p>
    <p>原创代码采用 <a href="code-license.html">MITNC-1.0</a>。第三方素材遵循各自许可。</p></footer>`
}
function tagUrl(tag){
  return 'tag-'+require('crypto').createHash('sha256').update(tag).digest('hex').slice(0,20)+'.html'
}
function article(p){
  return `<article>${p.column?'<a class="back" href="'+p.columnUrl+'">← '+e(p.column)+'</a>':''}<div class="en">${e(p.subtitle)}</div>
    <div class="meta">${info(p)}${p.updated?'<i></i>更新于 '+e(p.updated):''}</div>
    ${tagLinks(p.tags)}${p.body}
    ${copyright(p)}
    ${p.adjacent?'<div class="adjacent">'+p.adjacent+'</div>':''}
    <a href="./">← 返回首页</a></article><a class="top" href="#" aria-label="回到顶部">↑</a>`
}
function directory(toc){
  if(!toc?.length) return ''
  const level=Math.min(...toc.map(x=>x.level))
  return '<div class="toc"><strong>文章目录</strong>'+toc.map(x=>
    `<a href="#${x.anchor}" style="padding-left:${(x.level-level)*12}px">${e(x.title)}</a>`).join('')+'</div>'
}

function build(preview=false,history=require('./versions').read()){
  require('./manager').catalog()
  const out=preview?'.preview':'dist'
  const {posts,assets,site}=scan(preview)
  const siteName=site.name||'Journal'
  let beacon=''
  if(!preview && site.webAnalytics){
    if(!/^[a-f0-9]{32}$/i.test(site.webAnalytics))throw Error('Web Analytics 采集标识格式错误')
    const origin=new URL(site.url).origin
    beacon=`<script>if(location.origin===${JSON.stringify(origin)}){
      const beacon=document.createElement('script')
      beacon.type='module'
      beacon.src='https://static.cloudflareinsights.com/beacon.min.js'
      beacon.dataset.cfBeacon='{"token":"${site.webAnalytics}"}'
      document.body.append(beacon)
    }</script>`
  }
  const name=e(siteName)
  const year=new Date().getFullYear()
  const start=Number(site.copyrightStart)||year
  const footer=`<footer class="site-footer">© ${start<year?start+'–':''}<span id="current-year">${year}</span> ${e(site.author||siteName)} · <a href="versions.html" aria-label="版本更新日志">v${history.at(-1).version}</a></footer>`
  const brand=require('./brand')(site)
  const pages=new Map()
  const series=new Map(posts.filter(p=>p.column).map(p=>[p.column,p.columnUrl]))
  const search={
    step:size(site.search?.matches,5),
    groups:[
      {title:'专栏',limit:size(site.search?.recentColumns,3),items:[...series]},
      {title:'文章',limit:size(site.search?.recentPosts,5),items:posts.map(p=>[p.title,p.url,label(p)])}
    ]
  }
  let cards=[]
  function page(file,title,content,toc,count){
    const menu=['首页','文章','专栏','标签',...(site.about?['关于']:[])]
    const nav=menu.map((v,i)=>{
      const url=['index.html','archive.html','columns.html','tags.html','about.html'][i]
      const active=file.replace(/-page-\d+\.html$/,'.html')===url || (i===2 && file.startsWith('column-')) || (i===3 && file.startsWith('tag-'))
      return `<a href="${i?url:'./'}" class="${active?'current':''}">${icon(['home','archive','columns','tags','about'][i])}${v}</a>`
    }).join('')
    pages.set(file,`<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${e(title)} · ${name}</title>
<script>document.documentElement.dataset.theme=localStorage.theme||'light'</script>
${toc?'<link rel="stylesheet" href="katex.min.css">':''}<link rel="stylesheet" href="style.css">
<body class="${toc?'reading':''}"><aside><a class="brand" href="./">${brand}</a>
<nav>${nav}</nav>${directory(toc)}
<div class="theme"><button aria-label="亮色模式">${icon('sun')}</button><button aria-label="暗色模式">${icon('moon')}</button></div></aside>
<main><header class="${file==='index.html'?'home-head':''}"><h1>${e(title)}</h1>${count?'<div class="counts">'+count+'</div>':''}<button id="search" aria-label="搜索专栏或文章">${icon('search')}<span>搜索</span><kbd>Ctrl K</kbd></button></header>
${toc?.length?'<details class="mobile"><summary>文章目录</summary>'+directory(toc)+'</details>':''}${content}${footer}</main>
<dialog><div>${icon('search')}<input placeholder="搜索专栏名或文章标题" aria-label="关键词"><button onclick="this.closest('dialog').close()">关闭</button></div><section><p hidden>没有匹配的内容</p></section></dialog>
<script src="search.js"></script><script src="ui.js"></script>${beacon}</body></html>`)
  }
  cards=columns(posts,page,site.pagination)
  const terms=require('markdown-it')()
  page('content-license.html','内容许可','<article>'+terms.render(fs.readFileSync('CONTENT-LICENSE.md','utf8').replace('](LICENSE)','](code-license.html)'))+'</article>')
  page('code-license.html','代码许可','<article lang="en"><pre style="white-space:pre-wrap;overflow-wrap:anywhere">'+e(fs.readFileSync('LICENSE','utf8'))+'</pre></article>')
  const notes=require('markdown-it')({html:false,breaks:true})
  page('versions.html','更新日志',[...history].reverse().map(({version,date,notes:text})=>
    '<section class="release-entry"><h2>v'+version+'</h2><time>'+date+'</time>'+notes.render(text)+'</section>').join(''))
  page('index.html',site.home?.title||'Journal',profile(site.home?.profile,assets)+home(posts,cards,site.home))
  paginate(page,'archive.html','文章',posts,size(site.pagination?.articles,10),part=>timeline(part,posts))
  const groups=new Map()
  for(const p of posts)for(const tag of p.tags){
    if(!groups.has(tag))groups.set(tag,[])
    groups.get(tag).push(p)
  }
  const sorted=[...groups].sort(([a,x],[b,y])=>y.length-x.length||a.localeCompare(b,'zh'))
  const cloud=sorted.map(([tag,list])=>{
    paginate(page,tagUrl(tag),'# '+tag,list,size(site.pagination?.articles,10),part=>
      '<a class="back" href="tags.html">← 全部标签</a>'+rows(part,true))
    return `<a href="${tagUrl(tag)}" style="--hue:${tagHue(tag)};--weight:${list.length/sorted[0][1].length}"># ${e(tag)}<span>${list.length} 篇</span></a>`
  })
  page('tags.html','标签',cloud.length?'<div class="post-tags tag-cloud">'+cloud.join('')+'</div>':'<p>暂无标签</p>',null,groups.size+' 个标签')
  if(site.about) page('about.html','About','<article><p>'+e(site.about)+'</p></article>')
  for(const p of posts) page(p.url,label(p),article(p),p.toc)
  page('404.html','404','<section class="missing"><h2>找不到这个页面</h2><p>链接可能已失效，试试搜索文章或专栏。</p><a href="/">返回首页 '+icon('arrow')+'</a><a href="/archive.html">浏览文章</a></section>')
  pages.set('404.html',pages.get('404.html').replace('<meta charset="utf-8">','<meta charset="utf-8"><base href="/">'))
  fs.mkdirSync(out,{recursive:true})
  const web=require('./web')
  web.metadata(out,site,posts,pages,brand,preview)
  const revision=process.env.WORKERS_CI_COMMIT_SHA||process.env.CF_PAGES_COMMIT_SHA
  if(!preview && /^[0-9a-f]{40}$/.test(revision||''))
    fs.writeFileSync(out+'/version.txt',revision)
  fs.writeFileSync(out+'/search.js','const searchIndex='+JSON.stringify(search))
  for(const f of ['fonts','katex.min.css']){
    if(!fs.existsSync(out+'/'+f)) fs.cpSync('node_modules/katex/dist/'+f,out+'/'+f,{recursive:true})
  }
  for(const f of ['cover.jpg','style.css','ui.js']) assets.set(f,f)
  web.pictures(out,assets,pages)
  for(const [file,input] of assets) fs.copyFileSync(input,out+'/'+file)
  for(const [file,html] of pages) fs.writeFileSync(out+'/'+file,html)
  for(const file of fs.readdirSync(out)){
    if(/^(?:(?:(?:post|column|tag)-[a-f0-9]{20}|archive|columns|column-misc)(?:-page-\d+)?\.html|img-[a-f0-9]{20}\.\w+|about\.html)$/.test(file)
      && !pages.has(file) && !assets.has(file)) fs.unlinkSync(out+'/'+file)
  }
  return pages.size
}
if(require.main===module) console.log('生成页面',build(false,process.argv.includes('--history-stdin')?require('./versions').read(fs.readFileSync(0,'utf8')):undefined))
module.exports=build

