const fs=require('fs')
const {escape:e}=require('./content')
const crypto=require('crypto')

function pictures(out,assets,pages){
  const {Transformer}=require('@napi-rs/image')
  const variants=new Map()
  for(const [file,path] of assets){
    if(!/\.(png|jpe?g)$/i.test(file))continue
    const data=fs.readFileSync(path)
    if(data.length<16384||data.includes(Buffer.from('acTL')))continue
    const hash=crypto.createHash('sha256').update(data).digest('hex').slice(0,20)
    const opt='small-'+hash+'.webp'
    const dest=out+'/'+opt
    try{
      if(!fs.existsSync(dest)){
        const img=new Transformer(data)
        const {width,height,orientation}=img.metadataSync()
        if(orientation>1)continue
        if(width>1600)img.resize(1600,Math.round(height*1600/width))
        const result=img.webpSync(88)
        if(result.length>=data.length)continue
        fs.writeFileSync(dest,result)
      }
      variants.set(file,opt)
    }catch(error){console.warn('使用原图',file,error.message)}
  }
  for(const [file,html] of pages){
    pages.set(file,html.replace(/<img src="([^"]+)"/g,(tag,src)=>
      variants.has(src)?'<img src="'+variants.get(src)+'" data-full="'+src+'"':tag))
  }
  const used=new Set(variants.values())
  for(const f of fs.readdirSync(out))if(/^small-[a-f0-9]{20}\.webp$/.test(f)&&!used.has(f))fs.unlinkSync(out+'/'+f)
}

function metadata(out,site,posts,pages,brand,preview){
  const origin=(site.url||'http://localhost:4321').replace(/\/$/,'')
  const url=f=>origin+'/'+(f==='index.html'?'':f.replace(/\.html$/,''))
  const visible=posts.filter(p=>!p.draft)
  const articles=new Map(visible.map(p=>[p.url,p]))
  const locations=[]
  for(const [f,html] of pages){
    const p=articles.get(f),address=url(f)
    const title=html.match(/<title>([\s\S]*?)<\/title>/)[1]
    const desc=p?(p.description||p.subtitle||[p.column,p.title].filter(Boolean).join('：')):
      f==='index.html'?site.description||site.home?.title||site.name:undefined
    const image=url(p?.cover||'cover.jpg')
    const schema={'@context':'https://schema.org','@type':p?'BlogPosting':'WebSite',url:address,
      name:p?.title||site.name,description:desc,image}
    if(p)Object.assign(schema,{headline:p.title,license:url('content-license.html'),author:{'@type':'Person',name:p.author},
      datePublished:p.published||p.date,dateModified:p.updated||p.published||p.date,keywords:p.tags})
    const head=['<link rel="icon" href="/favicon.svg" type="image/svg+xml">',
      '<link rel="alternate" type="application/rss+xml" href="/rss.xml" title="'+e(site.name)+'">']
    if(f==='404.html'||preview)head.push('<meta name="robots" content="noindex">')
    if(f!=='404.html'){
      locations.push('<url><loc>'+e(address)+'</loc></url>')
      head.push('<link rel="canonical" href="'+e(address)+'">',
        '<meta property="og:title" content="'+title+'">',
        '<meta property="og:type" content="'+(p?'article':'website')+'">',
        '<meta property="og:url" content="'+e(address)+'">',
        '<meta property="og:image" content="'+e(image)+'">')
      if(desc)head.push('<meta name="description" content="'+e(desc)+'"><meta property="og:description" content="'+e(desc)+'">')
      if(p||f==='index.html')head.push('<script type="application/ld+json">'+JSON.stringify(schema).replaceAll('<','\\u003c')+'</script>')
    }
    pages.set(f,html.replace('</title>',()=>'</title>\n'+head.join('\n')))
  }
  const xml='<?xml version="1.0" encoding="UTF-8"?>\n'
  fs.writeFileSync(out+'/sitemap.xml',xml+'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'+locations.join('\n')+'</urlset>')
  const blocked=['ClaudeBot','Claude-User','Claude-SearchBot','Claude-Web','anthropic-ai']
  const exclude=blocked.map(bot=>'User-agent: '+bot).join('\n')+'\nDisallow: /\n\n'
  fs.writeFileSync(out+'/robots.txt',preview?'User-agent: *\nDisallow: /\n':exclude+'User-agent: *\nAllow: /\nSitemap: '+url('sitemap.xml')+'\n')
  const items=visible.map(p=>{
    const link=e(url(p.url))
    return '<item><title>'+e(p.title)+'</title><link>'+link+'</link><guid>'+link+'</guid><pubDate>'+
      new Date((p.published||p.date)+'T00:00:00Z').toUTCString()+'</pubDate><description>'+
      e(p.description||p.subtitle||p.column||p.title)+'</description></item>'
  })
  fs.writeFileSync(out+'/rss.xml',xml+'<rss version="2.0"><channel><title>'+e(site.name)+'</title><link>'+e(origin)+'/</link><description>'+
    e(site.home?.title||site.name)+'</description>'+items.join('\n')+'</channel></rss>')
  const reed=brand.slice(brand.indexOf('<svg')).replace('<svg','<svg xmlns="http://www.w3.org/2000/svg" stroke="currentColor"').replace('viewBox="0 0 30 44"','viewBox="-7 0 44 44"').replace('><path','><style>svg{color:#b64023}@media(prefers-color-scheme:dark){svg{color:#7de3c5}}</style><path')
  fs.writeFileSync(out+'/favicon.svg',reed)
}
module.exports={pictures,metadata}
