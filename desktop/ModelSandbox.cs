using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

class SandboxWindow : Form {
    readonly string root=AppDomain.CurrentDomain.BaseDirectory;
    readonly WebView2 view=new WebView2();
    readonly Label status=new Label { Dock=DockStyle.Fill, TextAlign=ContentAlignment.MiddleCenter, Text="正在启动本地模型实验台…" };
    Process worker;
    IntPtr job;
    readonly string state;
    readonly int port;
    readonly bool attached;
    readonly string url;
    readonly string readyFile;
    readonly string log;
    static string Arg(string[] args,string key,string fallback) {
        for(int i=0;i+1<args.Length;i++)if(args[i]==key)return args[i+1];return fallback;
    }
    static int FreePort(){var l=new TcpListener(IPAddress.Loopback,0);l.Start();int p=((IPEndPoint)l.LocalEndpoint).Port;l.Stop();return p;}
    static string Profile(string[] args){
        string forwarded=Arg(args,"--connect-port",null);
        string normal=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"ModelSandbox");
        if(forwarded!=null){
            int n;if(!int.TryParse(forwarded,out n)||n<1||n>65535)throw new ArgumentException("转发端口必须为 1–65535");
            normal=Path.Combine(normal,"remote",n.ToString());
        }
        return Path.GetFullPath(Arg(args,"--state",normal));
    }
    public SandboxWindow(string[] args) {
        Text="Model Sandbox · 三维模型实验台"; Width=1440;Height=920;MinimumSize=new Size(780,520);WindowState=FormWindowState.Maximized;
        state=Profile(args);
        Directory.CreateDirectory(state);log=Path.Combine(state,"desktop-service.log");readyFile=Arg(args,"--ready-file",null);
        attached=Arg(args,"--connect-port",null)!=null;
        port=int.Parse(attached?Arg(args,"--connect-port",null):Arg(args,"--port",FreePort().ToString()));url="http://127.0.0.1:"+port;
        if(attached){Text="Model Sandbox · 云计算工作区";status.Text="正在连接本机转发端口 "+port+"…";}
        BackColor=Color.FromArgb(16,21,28);status.ForeColor=Color.White;Controls.Add(status);
        Shown+=async (s,e)=>{try{await StartApp();}catch(Exception ex){status.Text="启动失败："+ex.Message+"\n日志："+log;status.BringToFront();}};
        FormClosed+=(s,e)=>{if(job!=IntPtr.Zero)CloseHandle(job);if(worker!=null&&!worker.HasExited)worker.Kill();};
    }
    async Task StartApp(){
        if(!attached){
        string py=Path.Combine(root,"runtime","python.exe"),app=Path.Combine(root,"app");
        var info=new ProcessStartInfo(py,"-s -m uvicorn sandbox.service:app --host 127.0.0.1 --port "+port+" --no-access-log");
        info.WorkingDirectory=app;info.UseShellExecute=false;info.CreateNoWindow=true;info.RedirectStandardError=true;info.RedirectStandardOutput=true;
        info.EnvironmentVariables.Remove("PYTHONPATH");info.EnvironmentVariables.Remove("PYTHONHOME");
        info.EnvironmentVariables["PYTHONNOUSERSITE"]="1";info.EnvironmentVariables["PYTHONUTF8"]="1";info.EnvironmentVariables["HF_HUB_OFFLINE"]="1";
        info.EnvironmentVariables["MODEL_SANDBOX_STATE"]=state;info.EnvironmentVariables["MODEL_SANDBOX_PORTABLE"]="1";info.EnvironmentVariables["MODEL_SANDBOX_WORKERS"]=Path.Combine(root,"workers");
        info.EnvironmentVariables["PATH"]=Path.Combine(root,"runtime")+";"+Environment.SystemDirectory+";"+Environment.GetFolderPath(Environment.SpecialFolder.Windows);
        worker=new Process{StartInfo=info}; object logLock=new object();
        DataReceivedEventHandler output=(s,e)=>{if(e.Data!=null){lock(logLock)File.AppendAllText(log,e.Data+Environment.NewLine);}};
        worker.ErrorDataReceived+=output;worker.OutputDataReceived+=output;worker.Start();job=BindJob(worker);worker.BeginErrorReadLine();worker.BeginOutputReadLine();
        bool ready=false;for(int i=0;i<300;i++){if(worker.HasExited)throw new Exception("服务退出 "+worker.ExitCode);
          try{var req=(HttpWebRequest)WebRequest.Create(url+"/api/models");req.Proxy=null;req.Timeout=1000;
            using(var response=await req.GetResponseAsync()){ready=true;break;}}catch(WebException){/* Startup probe retries until the service becomes ready. */}await Task.Delay(300);}
        if(!ready)throw new TimeoutException("本地服务启动超时");
        }else{
            using(var probe=new WebClient{Proxy=null}){
                var json=new System.Web.Script.Serialization.JavaScriptSerializer();
                var response=json.Deserialize<System.Collections.Generic.Dictionary<string,object>>(await probe.DownloadStringTaskAsync(new Uri(url+"/api/compute")));
                if(!response.ContainsKey("service")||!Object.Equals(response["service"],"model-sandbox")||
                   !response.ContainsKey("protocol")||!Object.Equals(response["protocol"],1))throw new InvalidDataException("此端口没有兼容的 Model Sandbox 云端服务");
            }
        }
        File.WriteAllText(Path.Combine(state,"desktop-port.txt"),port.ToString(),System.Text.Encoding.ASCII);
        var env=await CoreWebView2Environment.CreateAsync(null,Path.Combine(state,"WebView2"));
        view.Dock=DockStyle.Fill;Controls.Add(view);await view.EnsureCoreWebView2Async(env);view.BringToFront();
        view.CoreWebView2.NavigationStarting+=(s,e)=>{Uri dest;if(!Uri.TryCreate(e.Uri,UriKind.Absolute,out dest)||dest.GetLeftPart(UriPartial.Authority)!=url)e.Cancel=true;};
        view.CoreWebView2.NewWindowRequested+=(s,e)=>{e.Handled=true;};
        view.CoreWebView2.WebMessageReceived+=(s,e)=>{if(!e.Source.StartsWith(url+"/",StringComparison.Ordinal))return;
          var message=e.TryGetWebMessageAsString();
          if(message.StartsWith("connect-cloud:",StringComparison.Ordinal)){
              int forwarded;if(int.TryParse(message.Substring("connect-cloud:".Length),out forwarded)&&forwarded>=1&&forwarded<=65535){
                  Process.Start(new ProcessStartInfo(Application.ExecutablePath,"--connect-port "+forwarded){UseShellExecute=false});
              }
              return;
          }
          if(!attached&&message=="choose-folder")using(var d=new FolderBrowserDialog{Description="选择模型权重和分词器所在目录"}){
             if(d.ShowDialog(this)==DialogResult.OK){var json=new System.Web.Script.Serialization.JavaScriptSerializer();
               view.CoreWebView2.PostWebMessageAsJson(json.Serialize(new {folder=d.SelectedPath}));}}};
        view.CoreWebView2.NavigationCompleted+=(s,e)=>{if(readyFile!=null&&e.IsSuccess)File.WriteAllText(readyFile,url);};
        await view.CoreWebView2.AddScriptToExecuteOnDocumentCreatedAsync(
            "window.modelSandboxCanAttach=true;window.modelSandboxAttached="+(attached?"true":"false")+";");
        view.CoreWebView2.Navigate(url+"/");
    }
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode)]static extern IntPtr CreateJobObject(IntPtr a,string name);
    [DllImport("kernel32.dll")]static extern bool SetInformationJobObject(IntPtr h,int type,IntPtr p,uint size);
    [DllImport("kernel32.dll")]static extern bool AssignProcessToJobObject(IntPtr h,IntPtr process);
    [DllImport("kernel32.dll")]static extern bool CloseHandle(IntPtr h);
    static IntPtr BindJob(Process p){
        // JOBOBJECT_EXTENDED_LIMIT_INFORMATION, x64; LimitFlags has byte offset 16.
        IntPtr h=CreateJobObject(IntPtr.Zero,null),buffer=Marshal.AllocHGlobal(144);
        try{Marshal.Copy(new byte[144],0,buffer,144);Marshal.WriteInt32(buffer,16,0x2000);
          if(h==IntPtr.Zero||!SetInformationJobObject(h,9,buffer,144)||!AssignProcessToJobObject(h,p.Handle)){
             if(h!=IntPtr.Zero)CloseHandle(h);p.Kill();throw new Exception("无法为本地计算进程建立生命周期管理");}return h;}
        finally{Marshal.FreeHGlobal(buffer);}
    }
    [STAThread]static void Main(string[] args){
        Application.EnableVisualStyles();Application.SetCompatibleTextRenderingDefault(false);
        string state=Profile(args);
        byte[] digest;using(var h=System.Security.Cryptography.SHA256.Create())digest=h.ComputeHash(System.Text.Encoding.UTF8.GetBytes(state.ToUpperInvariant()));
        bool first;using(var mutex=new Mutex(true,"Local\\ModelSandbox-"+BitConverter.ToString(digest,0,12),out first)){
          if(!first){MessageBox.Show("这个工作区已经打开。","Model Sandbox");return;}Application.Run(new SandboxWindow(args));}
    }
}
