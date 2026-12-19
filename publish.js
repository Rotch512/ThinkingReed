const fs=require('fs')
const versions=require('./versions')
const {execFile}=require('child_process')
const run=require('util').promisify(execFile)
const remote='https://github.com/Rotch512/ThinkingReed.git'
let busy=false
const git=(...args)=>runGit({},...args)
async function runGit(env,...args){
  try{
    return (await run('git',args,{windowsHide:true,timeout:180000,maxBuffer:8*1024*1024,
      env:{...process.env,...env,GIT_TERMINAL_PROMPT:'0'}})).stdout.trim()
  }catch(e){
    if(e.code==='ENOENT')throw Error('未安装 Git')
    const msg=e.stderr||''
    if(/non-fast-forward|fetch first/i.test(msg))throw Error('远端有新提交，请先同步再发布')
    if(/authentication|permission|not found|denied|credentials/i.test(msg))throw Error('请检查 GitHub 登录状态和仓库权限')
    throw Error('Git '+args[0]+' 失败，请检查网络和仓库状态。'+msg.replace(/https?:\/\/\S+/g,'').slice(-220))
  }
}
const categories=['新增博客','更新博客','删除博客','网站升级','修复问题','配置调整','其他']
function subject(category,reason='',version){
  if(!categories.includes(category))throw Error('请选择更新类别')
  if(typeof reason!=='string'||/[\x00-\x1f\x7f]/.test(reason))throw Error('更新理由请使用单行文字')
  const stamp=new Date(Date.now()+8*3600000).toISOString().slice(0,19).replace(/[-:]/g,'').replace('T','_')
  return stamp+' [v'+version+'] ['+category+']'+(reason.trim()?' '+reason.trim():'')
}
const sources=':(glob)papers/*/src/**'
async function stageAll(stage){
  await stage('add','-A','--','.')
  // A nested .gitignore in a sample project may exclude part of the article.
  if(await stage('ls-files','--others','--ignored','--exclude-standard','-z','--',sources))
    await stage('add','-f','--',sources)
}
async function summary(){
  const diff=(await git('diff','HEAD','--name-status','--no-renames','-z')).split('\0')
  const changes=new Map()
  for(let i=0;i+1<diff.length;i+=2)changes.set(diff[i+1],diff[i])
  for(const file of (await git('ls-files','--others','--exclude-standard','-z')).split('\0'))
    if(file)changes.set(file,'A')
  for(const file of (await git('ls-files','--others','--ignored','--exclude-standard','-z','--',sources)).split('\0'))
    if(file)changes.set(file,'A')
  const papers=new Map(),site=[0,0,0]
  const index=kind=>kind==='A'?0:kind==='D'?2:1
  for(const [file,kind] of changes){
    const match=file.match(/^papers\/([^/]+)\/(.+)$/)
    if(!match){site[index(kind)]++;continue}
    const [,id,rel]=match
    if(rel==='main.md'||!papers.has(id))papers.set(id,rel==='main.md'?index(kind):1)
  }
  const counts=[0,0,0]
  for(const n of papers.values())counts[n]++
  const suggested=papers.size?(counts[1]||counts[0]&&counts[2]?1:counts[0]?0:2):
    [...changes.keys()].every(f=>/^(site\.yaml|cover\.jpg|avatar\.)/.test(f))?5:3
  const pending=Number(await git('rev-list','--count','origin/main..HEAD'))
  const history=versions.read(),version=history.at(-1).version
  const fingerprint=require('crypto').createHash('sha256').update(JSON.stringify([history,...changes])).digest('hex')
  const draft=fs.existsSync('release-draft.yaml')?require('yaml').parse(fs.readFileSync('release-draft.yaml','utf8')):null
  return {counts,site,pending,categories,suggested:categories[suggested],fingerprint,version,
    draft:draft&&versions.higher(draft.version,version)?draft:null}
}
async function pushRelease(next,message,site){
  // Keep the active version and working index untouched until the push succeeds.
  const dir=fs.mkdtempSync('.git/release-')
  const env={GIT_INDEX_FILE:require('path').resolve(dir,'index')}
  const stage=(...args)=>runGit(env,...args)
  try{
    const old=await git('rev-parse','HEAD')
    fs.writeFileSync(dir+'/history',require('yaml').stringify(next))
    const blob=await git('hash-object','-w',dir+'/history')
    await stage('read-tree',old)
    await stageAll(stage)
    await stage('update-index','--add','--cacheinfo','100644,'+blob+',versions.yaml')
    const tree=await stage('write-tree')
    const sha=await git('commit-tree',tree,'-p',old,'-m',message)
    await git('push','origin',sha+':refs/heads/main')
    await git('update-ref','refs/heads/main',sha,old)
    versions.write(next)
    await git('read-tree',sha)
    return {sha,title:message,site,unchanged:false}
  }finally{fs.rmSync(dir,{recursive:true,force:true})}
}
function url(){
  const site=require('yaml').parse(fs.readFileSync('site.yaml','utf8'))
  if(!/^https:\/\/[a-z0-9.-]+\/?$/i.test(site.url))throw Error('请检查 site.yaml 中的网站地址')
  return site.url.replace(/\/$/,'')
}
async function publish({category,reason,fingerprint,release}={}){
  if(busy)throw Error('正在发布，请稍候')
  busy=true
  try{
    const site=url()
    if(!fs.existsSync('.git')||await git('branch','--show-current')!=='main'||
      await git('remote','get-url','--push','origin')!==remote)throw Error('请检查 main 分支和 GitHub 仓库地址')
    const before=await summary()
    if(before.fingerprint!==fingerprint)throw Error('文件列表已变化，请重新确认发布')
    const history=versions.read()
    if(await git('ls-tree','--name-only','HEAD','--','versions.yaml')){
      const committed=versions.read(await git('show','HEAD:versions.yaml'))
      if(committed.some((item,i)=>item.version!==history[i]?.version||item.date!==history[i]?.date))
        throw Error('禁止修改或删除已有版本号及日期')
    }
    const next=release?versions.append(history,release):history
    const message=subject(category,reason,next.at(-1).version)
    if(!release&&!before.counts.some(Boolean)&&!before.site.some(Boolean)&&!before.pending)
      return {sha:await git('rev-parse','HEAD'),title:await git('log','-1','--format=%s'),site,unchanged:true}
    const task=run(process.execPath,['build.js','--history-stdin'],{windowsHide:true,timeout:120000})
    task.child.stdin.end(JSON.stringify(next))
    await task.catch(e=>{throw Error('构建失败，未上传。'+(e.stderr||e.message).slice(0,350))})
    if((await summary()).fingerprint!==fingerprint)throw Error('构建期间文件列表已变化，请重新确认发布')
    if(release)return await pushRelease(next,message,site)
    await stageAll(git)
    const files=(await git('diff','--cached','--name-only','--no-renames','-z')).split('\0').filter(Boolean)
    if(files.length)await git('commit','-m',message)
    const sha=await git('rev-parse','HEAD')
    const title=await git('log','-1','--format=%s')
    const result=await git('push','--porcelain','-u','origin','main')
    return {sha,title,site,unchanged:result.includes('[up to date]')}
  }finally{busy=false}
}
async function status(sha){
  if(!/^[0-9a-f]{40}$/.test(sha))throw Error('版本号无效')
  const response=await fetch(url()+'/version.txt?t='+Date.now(),{signal:AbortSignal.timeout(6000),redirect:'error'})
  return {live:response.ok&&(await response.text()).trim()===sha}
}
module.exports={publish,status,summary,get busy(){return busy}}
