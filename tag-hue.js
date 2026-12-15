// Stable across pages, sorting, and additions to the tag list.
module.exports=function tagHue(tag){
  return [...tag.trim().toLowerCase()].reduce((h,c)=>(177*h+c.codePointAt(0))%360,0)
}
