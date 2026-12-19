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
if(article && document.querySelector('main > .top')){
  const home=document.createElement('a')
  home.href='./'
  home.className='home-toggle'
  home.setAttribute('aria-label','返回首页')
  home.append(document.querySelector('aside nav a svg').cloneNode(true))
  document.body.append(home)

  const picker=document.createElement('div')
  picker.className='reading-size'
  picker.setAttribute('role','group')
  picker.setAttribute('aria-label','正文字号')
  const sizes={small:'小',medium:'中',large:'大'}
  function setSize(value){
    const size=Object.hasOwn(sizes,value)?value:'medium'
    document.body.dataset.readingSize=size
    for(const button of picker.children)button.setAttribute('aria-pressed',String(button.value===size))
    window.dispatchEvent(new Event('reading-resize'))
  }
  for(const [value,label] of Object.entries(sizes)){
    const button=document.createElement('button')
    button.type='button'
    button.value=value
    button.textContent=label
    button.onclick=()=>{
      setSize(value)
      localStorage.setItem('readingSize',value)
    }
    picker.append(button)
  }
  const narrow=matchMedia('(max-width:860px)')
  function placePicker(){
    if(narrow.matches)document.querySelector('main > header').after(picker)
    else document.querySelector('aside .theme').before(picker)
  }
  narrow.addEventListener('change',placePicker)
  placePicker()
  setSize(localStorage.getItem('readingSize'))
  window.addEventListener('storage',e=>{if(e.key==='readingSize')setSize(e.newValue)})
}
if(article?.querySelector('img')){
  const viewer=document.createElement('dialog')
  viewer.className='viewer'
  viewer.setAttribute('aria-label','查看原图')
  viewer.innerHTML='<img draggable="false" alt=""><footer><button aria-label="缩小">−</button><button aria-label="还原大小">100%</button><button aria-label="放大">＋</button><button aria-label="关闭图片">关闭</button></footer>'
  document.body.append(viewer)
  const picture=viewer.querySelector('img')
  const caption=document.createElement('p')
  caption.className='viewer-caption'
  picture.after(caption)
  const [minus,reset,plus,close]=viewer.querySelectorAll('button')
  let scale=1,x=0,y=0,drag=null
  function zoom(value){
    scale=Math.max(1,Math.min(8,value))
    const limitX=Math.max(0,(picture.offsetWidth*scale-viewer.clientWidth)/2)
    const limitY=Math.max(0,(picture.offsetHeight*scale-viewer.clientHeight+90)/2)
    x=Math.max(-limitX,Math.min(limitX,x))
    y=Math.max(-limitY,Math.min(limitY,y))
    picture.style.transform='translate('+x+'px,'+y+'px) scale('+scale+')'
    picture.style.cursor=scale>1?'grab':'zoom-in'
    reset.textContent=Math.round(scale*100)+'%'
    minus.disabled=scale<=1
    plus.disabled=scale>=8
  }
  reset.onclick=()=>zoom(1)
  minus.onclick=()=>zoom(scale/1.4)
  plus.onclick=()=>zoom(scale*1.4)
  close.onclick=()=>viewer.close()
  viewer.onclick=e=>{if(e.target===viewer)viewer.close()}
  viewer.onclose=()=>{drag=null;picture.removeAttribute('src')}
  viewer.onwheel=e=>{e.preventDefault();zoom(scale*(e.deltaY<0?1.15:1/1.15))}
  viewer.onkeydown=e=>{
    if(e.key==='+'||e.key==='=')plus.click()
    if(e.key==='-')minus.click()
    if(e.key==='0')reset.click()
  }
  picture.onpointerdown=e=>{
    if(!e.isPrimary)return
    picture.setPointerCapture(e.pointerId)
    drag={x:e.clientX-x,y:e.clientY-y}
  }
  picture.onpointermove=e=>{
    if(!drag||!e.isPrimary)return
    x=e.clientX-drag.x;y=e.clientY-drag.y
    zoom(scale)
  }
  picture.onpointerup=e=>{if(e.isPrimary&&drag&&scale===1)zoom(2);drag=null}
  picture.onpointercancel=()=>{drag=null}
  for(const image of article.querySelectorAll('img')){
    if(image.closest('a'))continue
    image.tabIndex=0
    image.setAttribute('role','button')
    image.setAttribute('aria-label','放大图片 '+image.alt)
    image.onclick=()=>{
      x=y=0
      picture.alt=image.alt
      const label=image.closest('.paper-figure')?.querySelector('.figure-label')
      caption.textContent=label?.textContent||image.alt
      picture.src=image.dataset.full||image.src
      viewer.showModal()
      zoom(1)
    }
    image.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();image.click()}}
  }
}
if(article){
  // The static fallback keeps the whole equation with its punctuation.
  // Restore KaTeX's earlier break points, leaving the final base and the
  // punctuation in a single atomic inline box. Keep MathML intact.
  for(const group of article.querySelectorAll('.punct-group > eq:first-child')){
    const visual=group.querySelector('.katex > .katex-html')
    if(!visual||visual.childElementCount<2)continue
    const last=visual.lastElementChild
    if(!last.classList.contains('base'))continue
    const box=group.parentElement
    const tail=group.cloneNode(false)
    const katex=visual.parentElement.cloneNode(false)
    const fragment=visual.cloneNode(false)
    fragment.append(last)
    katex.append(fragment)
    tail.append(katex)
    box.before(group)
    box.prepend(tail)
  }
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
      const mark=run.closest('.punct-group')?.querySelector('.end-mark')
      const available=widths.get(parent)-(mark?.getBoundingClientRect().width||0)
      const natural=run.getBoundingClientRect().width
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
  window.addEventListener('reading-resize',layoutMath)
}

const links=[...document.querySelectorAll('aside .toc a')]
if(links.length){
  const headings=links.map(a=>document.getElementById(a.hash.slice(1)))
  const mobile=document.querySelector('details.mobile')
  const list=mobile.querySelector('.toc')
  const items=[...list.querySelectorAll('a')]
  const toggle=document.createElement('button')
  toggle.className='toc-toggle'
  toggle.setAttribute('aria-label','打开文章目录')
  toggle.setAttribute('aria-haspopup','dialog')
  toggle.setAttribute('aria-controls','toc-sheet')
  toggle.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 5h1m4 0h13M3 12h1m4 0h13M3 19h1m4 0h13"/></svg>'
  const sheet=document.createElement('dialog')
  sheet.id=sheet.className='toc-sheet'
  sheet.setAttribute('aria-labelledby','toc-title')
  sheet.innerHTML='<div class="sheet-head"><strong id="toc-title">文章目录</strong><button aria-label="关闭目录">×</button></div>'
  const handle=sheet.firstElementChild
  list.querySelector('strong').remove()
  sheet.append(list)
  mobile.remove()
  document.body.append(toggle,sheet)
  let previous=-1,startY=null
  toggle.onclick=()=>{
    mark()
    sheet.showModal()
    const item=items[previous]
    list.scrollTop=item.offsetTop-list.offsetTop-(list.clientHeight-item.offsetHeight)/2
  }
  sheet.onclick=e=>{
    if(e.target.closest('a,button')||e.clientY<sheet.getBoundingClientRect().top)sheet.close()
  }
  handle.onpointerdown=e=>{
    if(!e.isPrimary||e.target.closest('button'))return
    handle.setPointerCapture(e.pointerId)
    startY=e.clientY
  }
  handle.onpointermove=e=>{
    if(startY!==null&&e.isPrimary)sheet.style.transform='translateY('+Math.max(0,e.clientY-startY)+'px)'
  }
  function clearDrag(){startY=null;sheet.style.transform=''}
  handle.onpointerup=e=>{
    if(startY!==null&&e.clientY-startY>60)sheet.close()
    clearDrag()
  }
  handle.onpointercancel=sheet.onclose=clearDrag
  matchMedia('(max-width:860px)').addEventListener('change',()=>sheet.close())
  function mark(){
    let i=headings.findLastIndex(h=>h.getBoundingClientRect().top<=65)
    if(scrollY>0&&scrollY+innerHeight>=document.documentElement.scrollHeight-2)i=links.length-1
    i=Math.max(0,i)
    if(i===previous)return
    for(const group of [links,items]){
      group[previous]?.classList.remove('current')
      group[previous]?.removeAttribute('aria-current')
      group[i].classList.add('current')
      group[i].setAttribute('aria-current','location')
    }
    const active=links[i]
    if(active.parentElement.clientHeight){
      const rect=active.getBoundingClientRect(), box=active.parentElement.getBoundingClientRect()
      if(rect.top<box.top || rect.bottom>box.bottom) active.parentElement.scrollTop+=rect.top-box.top-box.height/3
    }
    previous=i
  }
  addEventListener('scroll',mark,{passive:true})
  addEventListener('load',mark)
  addEventListener('reading-resize',mark)
  mark()
}

