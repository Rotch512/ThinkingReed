document.getElementById('current-year').textContent=new Date().getFullYear()
for(const button of document.querySelectorAll('.code-bar button')){
  button.onclick=async()=>{
    button.disabled=true
    const code=button.closest('.snippet').querySelector('code')
    try{
      await navigator.clipboard.writeText(code.textContent)
      button.textContent='已复制'
    }catch{
      const range=document.createRange()
      range.selectNodeContents(code)
      const selection=getSelection()
      selection.removeAllRanges()
      selection.addRange(range)
      button.textContent='已选中，请手动复制'
    }
    setTimeout(()=>{button.textContent='复制代码';button.disabled=false},1800)
  }
}
const dialog=document.querySelector('dialog'),input=dialog.querySelector('input')
function show(){input.value="";renderSearch();dialog.showModal();input.focus()}
document.querySelector('#search').onclick=show
document.addEventListener('keydown',e=>{
 if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();show()}
})
function renderSearch(){
 const query=input.value.trim().toLowerCase()
 const panel=dialog.querySelector('section')
 panel.replaceChildren()
 panel.scrollTop=0
 for(const {title,limit,items} of searchIndex.groups){
   const matches=query?items.filter(([name])=>name.toLowerCase().includes(query)):items
   if(!matches.length)continue
   const group=document.createElement('section')
   group.className='result-group'
   const heading=document.createElement('strong')
   heading.textContent=(query?'':'近期')+title
   const more=document.createElement('button')
   more.textContent='查看更多 ↓'
   more.setAttribute('aria-label','查看更多'+title)
   group.append(heading,more)
   let shown=0
   function append(count){
     for(const [name,url,text] of matches.slice(shown,shown+count)){
       const a=document.createElement('a')
       a.href=url
       a.textContent=text||name
       group.insertBefore(a,more)
       shown++
     }
     more.hidden=shown===matches.length
   }
   append(query?searchIndex.step:limit)
   more.onclick=()=>{
     const first=shown
     append(searchIndex.step)
     group.querySelectorAll('a')[first]?.focus()
   }
   panel.append(group)
 }
 if(!panel.childElementCount){
   const msg=document.createElement('p')
   msg.textContent='没有匹配的内容'
   panel.append(msg)
 }
}
input.oninput=renderSearch
input.onkeydown=e=>{if(e.key==='Enter')dialog.querySelector('a:not([hidden])')?.click()}
dialog.onclick=e=>{if(e.target===dialog||e.target.closest('a'))dialog.close()}
document.querySelectorAll('.theme button').forEach((button,i)=>button.onclick=()=>{
 document.documentElement.dataset.theme=localStorage.theme=i?'dark':'light'
})


// Compare the actual typeset box, not scrollWidth, which includes glyph overhang.
window.addEventListener('storage',e=>{
  if(e.key==='theme')document.documentElement.dataset.theme=e.newValue||'light'
})
const article=document.querySelector('article')
if(article){
  const displays=[...article.querySelectorAll('eqn > .katex-display')]
  const runs=[...article.querySelectorAll('eq .katex-html > .base')]
  function layoutMath(){
    for(const run of runs)if(run.style.zoom)run.style.zoom=''
    const widths=new Map()
    const adjustments=[]
    for(const run of runs){
      const parent=run.closest('p,li,td,th,blockquote,div,h1,h2,h3,h4,h5,h6,article')
      if(!widths.has(parent)){
        const style=getComputedStyle(parent)
        widths.set(parent,parent.clientWidth-parseFloat(style.paddingLeft)-parseFloat(style.paddingRight))
      }
      const available=widths.get(parent),natural=run.getBoundingClientRect().width
      if(available>0&&natural>available)adjustments.push([run,available*.96/natural])
    }
    const wide=displays.map(d=>d.getBoundingClientRect().width>d.parentElement.getBoundingClientRect().width)
    for(const [run,scale] of adjustments)run.style.zoom=scale
    displays.forEach((d,i)=>d.parentElement.classList.toggle('wide-math',wide[i]))
  }
  let lastWidth
  new ResizeObserver(([entry])=>{
    if(lastWidth===entry.contentRect.width)return
    lastWidth=entry.contentRect.width
    layoutMath()
  }).observe(article)
  document.fonts.ready.then(layoutMath)
  document.fonts.addEventListener('loadingdone',layoutMath)
}

const links=[...document.querySelectorAll('aside .toc a')]
if(links.length){
  const headings=links.map(a=>document.getElementById(a.hash.slice(1)))
  let previous
  function mark(){
    let i=headings.findLastIndex(h=>h.getBoundingClientRect().top<=65)
    if(window.scrollY+innerHeight>=document.documentElement.scrollHeight-2) i=links.length-1
    const active=links[Math.max(0,i)]
    if(active===previous) return
    previous?.classList.remove('current')
    active.classList.add('current')
    if(active.parentElement.clientHeight){
      const rect=active.getBoundingClientRect(), box=active.parentElement.getBoundingClientRect()
      if(rect.top<box.top || rect.bottom>box.bottom) active.parentElement.scrollTop+=rect.top-box.top-box.height/3
    }
    previous=active
  }
  addEventListener('scroll',mark,{passive:true})
  addEventListener('load',mark)
  mark()
}

