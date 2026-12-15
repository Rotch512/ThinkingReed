const fs=require('fs')
const {execFile}=require('child_process')
const run=require('util').promisify(execFile)
const remote='https://github.com/Rotch512/ThinkingReed.git'
let busy=false
async function git(...args){
  try{
    return (await run('git',args,{windowsHide:true,timeout:180000,maxBuffer:8*1024*1024,
      env:{...process.env,GIT_TERMINAL_PROMPT:'0'}})).stdout.trim()
  }catch(e){
    if(e.code==='ENOENT')throw Error('未安装 Git')
    const msg=e.stderr||''
    if(/non-fast-forward|fetch first/i.test(msg))throw Error('远端有新提交，请先同步再发布')
    if(/authentication|permission|not found|denied|credentials/i.test(msg))throw Error('请检查 GitHub 登录状态和仓库权限')
    throw Error('Git '+args[0]+' 失败，请检查网络和仓库状态。'+msg.replace(/https?:\/\/\S+/g,'').slice(-220))
  }
}
function subject(files){
  const type=files.every(f=>f.startsWith('papers/'))?'Paper':
    files.every(f=>f==='site.yaml'||f==='cover.jpg'||f.startsWith('avatar.'))?'Config':'Site'
  const stamp=new Date(Date.now()+8*3600000).toISOString().slice(0,19).replace(/[-:]/g,'').replace('T','_')
  return stamp+'_Update'+type
}
function url(){
  const site=require('yaml').parse(fs.readFileSync('site.yaml','utf8'))
  if(!/^https:\/\/[a-z0-9.-]+\/?$/i.test(site.url))throw Error('请检查 site.yaml 中的网站地址')
  return site.url.replace(/\/$/,'')
}
async function publish(){
  if(busy)throw Error('正在发布，请稍候')
  busy=true
  try{
    const site=url()
    if(!fs.existsSync('.git')||await git('branch','--show-current')!=='main'||
      await git('remote','get-url','--push','origin')!==remote)throw Error('请检查 main 分支和 GitHub 仓库地址')
    await run(process.execPath,['build.js'],{windowsHide:true,timeout:120000})
      .catch(e=>{throw Error('构建失败，未上传。'+(e.stderr||e.message).slice(0,350))})
    await git('add','-A','--','.')
    const files=(await git('diff','--cached','--name-only','--no-renames','-z')).split('\0').filter(Boolean)
    if(files.length)await git('commit','-m',subject(files))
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
module.exports={publish,status,get busy(){return busy}}
