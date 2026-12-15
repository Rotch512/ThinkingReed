module.exports=function brand(site){
  const e=require('markdown-it')().utils.escapeHtml
  const siteName=site.name||'Journal',name=e(siteName)
  const pos=site.accentLetter?siteName.indexOf(site.accentLetter):-1
  const brand=pos<0?name:'<span class="brand-intro">'+e(siteName.slice(0,pos).trimEnd())+'</span> <span class="initial">'+e(siteName[pos])+'</span>'+e(siteName.slice(pos+1))
  return brand+'<svg class="reed" viewBox="0 0 30 44" aria-hidden="true"><path d="M11 43Q9 21 22 8M9 42Q7 27 3 22M12 39Q16 28 26 24" fill="none" stroke-width="1.25"/><path fill="currentColor" stroke="none" d="M10 42Q9 29 1 19Q2 32 10 42M12 41Q16 27 29 22Q21 29 12 41M12 32Q11 25 7 14Q12 18 12 32M16 19Q16 10 22 4L21 9 27 1 25 7 30 4 24 12 27 11Q21 17 16 19"/></svg>'
}
