// Own GPU bridge: D3D11 compute, no external fluid library or CUDA installation.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>
#include <wrl/client.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
using Microsoft::WRL::ComPtr;
#define API extern "C" __declspec(dllexport)
static thread_local std::string lastError;
void check(HRESULT hr,const char* where){if(FAILED(hr))throw std::runtime_error(std::string(where)+" HRESULT="+std::to_string(unsigned(hr)));}
struct F4 {float x=0,y=0,z=0,w=0;};
struct Params {
 unsigned N,nx,ny,nz;float d,h,poly,spiky;float rest,dt,gravity,viscosity;
 float cohesion,simtime,pump,voxel;unsigned sx,sy,sz,maxVertices;
 unsigned maxFaces,pumpEvent,nozzleWidth,nozzleLayers;F4 origin,surfOrigin;
 unsigned pumpPhase,testMode,pad0,pad1;
 F4 sheet;F4 film;F4 flow;F4 aniso;F4 testSource;
};
struct Buffer {ComPtr<ID3D11Buffer> data,staging;ComPtr<ID3D11ShaderResourceView> srv;ComPtr<ID3D11UnorderedAccessView> uav;unsigned bytes=0,stride=0;};
struct GPU {
 ComPtr<ID3D11Device> device;ComPtr<ID3D11DeviceContext> ctx;
 ComPtr<ID3D11Buffer> constants;
 std::map<std::string,ComPtr<ID3D11ComputeShader>> shaders;
 Buffer p[3],velocity,rawVelocity,aux,spawn,head,next,stats,drain,field,cells,meshpos[2],meshfaces;
 Buffer cellcounts,cursor,sums[3],offsets[2];unsigned scanN[3]={};
 Buffer reference[2];Buffer sheetInfo,partners,claims;
 Buffer shape,shapeMask,anisoField,renderRadii,filmShape,filmMask,filmField;std::vector<F4> hostShapes;
 Buffer testStats;double testData[100]={};unsigned testStep=0;
 Params c{};int current=0;unsigned capacity=0,gridCount=0,surfaceCount=0;
 std::string adapter;std::vector<F4> initialP,initialV,hostP,hostV;
 std::vector<float> positions,velocities,radii,vertices;std::vector<int> faces;
 float metrics[8]={},timing[4]={},sheetMetrics[8]={},flowMetrics[8]={};double pumpClock=0;float lastSheet=0;unsigned recycled=0,totalSplits=0,totalMerges=0,totalEdge=0;
 ComPtr<ID3D11Query> disjoint,stampA,stampB;
 GPU(float spacing,const char* shaderfile){
  if(spacing<.03f||spacing>.15f)throw std::runtime_error("Particle spacing outside .03 .. .15 m");
  ComPtr<IDXGIFactory1> factory;check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)),"DXGI factory");
  ComPtr<IDXGIAdapter1> selected;
  for(unsigned i=0;;i++){ComPtr<IDXGIAdapter1> a;if(factory->EnumAdapters1(i,&a)==DXGI_ERROR_NOT_FOUND)break;
   DXGI_ADAPTER_DESC1 desc{};a->GetDesc1(&desc);if(desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)continue;
   if(!selected||desc.VendorId==0x10de)selected=a;if(desc.VendorId==0x10de)break;
  }
  if(!selected)throw std::runtime_error("No hardware GPU adapter found");
  DXGI_ADAPTER_DESC1 desc{};selected->GetDesc1(&desc);char name[256]={};
  WideCharToMultiByte(CP_UTF8,0,desc.Description,-1,name,256,nullptr,nullptr);adapter=name;
  D3D_FEATURE_LEVEL level=D3D_FEATURE_LEVEL_11_0;
  check(D3D11CreateDevice(selected.Get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,0,&level,1,D3D11_SDK_VERSION,&device,nullptr,&ctx),"D3D11 hardware device");
  std::ifstream input(shaderfile,std::ios::binary);if(!input)throw std::runtime_error("Cannot read pbf_gpu.hlsl");
  std::string source((std::istreambuf_iterator<char>(input)),{});
  for(auto entry:{"ClearSpawn","Collect","Inject","Predict","CountGrid","ScanGroups","AddOffsets","SetGridEnd","ScatterIndices","GatherSorted","IdentityIndices","Lambda","Correct","Velocity","Finish","Diagnose","DensityField","Anisotropy","AnisotropicField","DropletVisibility","SurfaceVertices","SurfaceFaces","SmoothSurface","SheetDetect","SheetPairs","SheetSplit","MergePairs","SheetMerge","AliveFlags","Compact","EdgeRefine","SheetDisplacement","ApplySheetShift","ResampleShiftVelocity","ThinFilmField","ProjectThinFilm","FilmEmit","FilmAlive","FilmCrossings","FilmInventory"}){
   ComPtr<ID3DBlob> code,log;
   HRESULT hr=D3DCompile(source.data(),source.size(),shaderfile,nullptr,nullptr,entry,"cs_5_0",D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&code,&log);
   if(FAILED(hr))throw std::runtime_error(std::string(entry)+": "+(log?std::string((char*)log->GetBufferPointer(),log->GetBufferSize()):"compile failed"));
   check(device->CreateComputeShader(code->GetBufferPointer(),code->GetBufferSize(),nullptr,&shaders[entry]),entry);
  }
  c.d=spacing;c.h=spacing*2;c.rest=1;const float pi=3.14159265358979323846f;
  c.poly=315/(64*pi*std::pow(c.h,9))*spacing*spacing*spacing;
  c.spiky=-45/(pi*std::pow(c.h,6))*spacing*spacing*spacing;
  c.rest=0;for(int z=-2;z<=2;z++)for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++){
   float a=std::max(0.f,c.h*c.h-(x*x+y*y+z*z)*spacing*spacing);c.rest+=c.poly*a*a*a;
  }
  c.origin={-3.2f,-3.3f,-1,0};c.nx=unsigned(6.4f/c.h)+3;c.ny=unsigned(6.8f/c.h)+3;c.nz=unsigned(8.f/c.h)+3;
  gridCount=c.nx*c.ny*c.nz;c.surfOrigin={-2.95f,-3.05f,-.42f,0};
  c.maxVertices=600000;c.maxFaces=1200000;
  c.nozzleWidth=unsigned(2.03f/spacing);c.nozzleLayers=unsigned(.30f/spacing);
  auto append=[&](F4 a,F4 v){initialP.push_back(a);initialV.push_back(v);};
  for(float z=-.175f+spacing*.5f;z<.12f;z+=spacing)for(float y=-2.78f+spacing*.6f;y<1.59f-spacing*.6f;y+=spacing)
   for(float x=-2.67f+spacing*.6f;x<2.67f-spacing*.6f;x+=spacing)append({x,y,z,0},{});
  for(float z=4.155f+spacing*.5f;z<4.455f;z+=spacing)for(float y=.62f+spacing*.6f;y<2.95f-spacing*.6f;y+=spacing)
   for(float x=-1.015f+spacing*.5f;x<1.015f-spacing*.4f;x+=spacing)append({x,y,z,0},{0,-1.05f,0,0});
  c.N=unsigned(initialP.size());capacity=c.N+32768;for(auto& a:initialP)a.w=1;
  c.sheet={0,float(capacity),.20f,0};c.flow={0,0,4.f/180,.05f};
  c.aniso={1,4,25,.9f};c.film={0,.012f,12,0};
  for(auto& b:p)b=buffer(capacity,16);
  testStats=buffer(192,4);
  velocity=buffer(capacity,16);rawVelocity=buffer(capacity,16);aux=buffer(capacity,16);spawn=buffer(capacity,16);
  reference[0]=buffer(capacity,16);reference[1]=buffer(capacity,16);
  sheetInfo=buffer(capacity,16);partners=buffer(capacity,4);claims=buffer(capacity,4);
  filmShape=buffer(capacity*4,16);filmMask=buffer(gridCount,4);
  shape=buffer(capacity*4,16);shapeMask=buffer(gridCount,4);renderRadii=buffer(capacity,4);
  unsigned scratchCount=std::max(gridCount,capacity);
  head=buffer(scratchCount+1,4);next=buffer(capacity,4);stats=buffer(16,4);drain=buffer(capacity,4);
  cellcounts=buffer(scratchCount,4);cursor=buffer(gridCount,4);
  scanN[0]=scratchCount;scanN[1]=(scratchCount+255)/256;scanN[2]=(scanN[1]+255)/256;
  for(int i=0;i<3;i++)sums[i]=buffer((scanN[i]+255)/256,4);
  offsets[0]=buffer(scanN[1],4);offsets[1]=buffer(scanN[2],4);
  meshpos[0]=buffer(c.maxVertices,16);meshpos[1]=buffer(c.maxVertices,16);meshfaces=buffer(c.maxFaces,16);
  D3D11_BUFFER_DESC bd{};bd.ByteWidth=sizeof(Params);bd.Usage=D3D11_USAGE_DEFAULT;bd.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
  check(device->CreateBuffer(&bd,nullptr,&constants),"constants");
  D3D11_QUERY_DESC qd{D3D11_QUERY_TIMESTAMP_DISJOINT,0};check(device->CreateQuery(&qd,&disjoint),"timer");
  qd.Query=D3D11_QUERY_TIMESTAMP;check(device->CreateQuery(&qd,&stampA),"timestamp");check(device->CreateQuery(&qd,&stampB),"timestamp");
  reset();
 }
 Buffer buffer(unsigned count,unsigned stride){Buffer b;b.bytes=count*stride;b.stride=stride;
  D3D11_BUFFER_DESC bd{};bd.ByteWidth=b.bytes;bd.Usage=D3D11_USAGE_DEFAULT;bd.BindFlags=D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_UNORDERED_ACCESS;
  bd.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;bd.StructureByteStride=stride;
  check(device->CreateBuffer(&bd,nullptr,&b.data),"GPU buffer");
  D3D11_SHADER_RESOURCE_VIEW_DESC sd{};sd.Format=DXGI_FORMAT_UNKNOWN;sd.ViewDimension=D3D11_SRV_DIMENSION_BUFFER;sd.Buffer.NumElements=count;
  check(device->CreateShaderResourceView(b.data.Get(),&sd,&b.srv),"GPU SRV");
  D3D11_UNORDERED_ACCESS_VIEW_DESC ud{};ud.Format=DXGI_FORMAT_UNKNOWN;ud.ViewDimension=D3D11_UAV_DIMENSION_BUFFER;ud.Buffer.NumElements=count;
  check(device->CreateUnorderedAccessView(b.data.Get(),&ud,&b.uav),"GPU UAV");return b;
 }
 void unbind(){ID3D11ShaderResourceView* srv[12]={};ID3D11UnorderedAccessView* uav[8]={};ctx->CSSetShaderResources(0,12,srv);ctx->CSSetUnorderedAccessViews(0,8,uav,nullptr);}
 void dispatch(const char* entry,unsigned count,std::array<Buffer*,12> sr={},std::array<Buffer*,8> ur={},unsigned local=128){
  unbind();ctx->UpdateSubresource(constants.Get(),0,nullptr,&c,0,0);ID3D11Buffer* cb=constants.Get();ctx->CSSetConstantBuffers(0,1,&cb);
  ID3D11ShaderResourceView* srv[12];ID3D11UnorderedAccessView* uav[8];
  for(int i=0;i<12;i++)srv[i]=sr[i]?sr[i]->srv.Get():nullptr;
  for(int i=0;i<8;i++)uav[i]=ur[i]?ur[i]->uav.Get():nullptr;
  ctx->CSSetShaderResources(0,12,srv);ctx->CSSetUnorderedAccessViews(0,8,uav,nullptr);ctx->CSSetShader(shaders.at(entry).Get(),nullptr,0);
  ctx->Dispatch((count+local-1)/local,1,1);unbind();
 }
 void clear(Buffer& b,unsigned value=0){unbind();unsigned values[4]={value,value,value,value};ctx->ClearUnorderedAccessViewUint(b.uav.Get(),values);}
 void upload(Buffer& b,const void* source,unsigned bytes){unbind();D3D11_BOX box{0,0,0,bytes,1,1};ctx->UpdateSubresource(b.data.Get(),0,&box,source,0,0);}
 void queueRead(Buffer& b,unsigned bytes){if(!bytes)return;if(bytes>b.bytes)throw std::runtime_error("GPU read outside buffer");
  if(!b.staging){D3D11_BUFFER_DESC bd{};bd.ByteWidth=b.bytes;bd.Usage=D3D11_USAGE_STAGING;bd.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
   check(device->CreateBuffer(&bd,nullptr,&b.staging),"readback buffer");}
  unbind();D3D11_BOX box{0,0,0,bytes,1,1};ctx->CopySubresourceRegion(b.staging.Get(),0,0,0,0,b.data.Get(),0,&box);
 }
 void mapRead(Buffer& b,void* target,unsigned bytes){if(!bytes)return;
  D3D11_MAPPED_SUBRESOURCE mapped{};check(ctx->Map(b.staging.Get(),0,D3D11_MAP_READ,0,&mapped),"GPU map");
  std::memcpy(target,mapped.pData,bytes);ctx->Unmap(b.staging.Get(),0);
 }
 void read(Buffer& b,void* target,unsigned bytes){queueRead(b,bytes);mapRead(b,target,bytes);}
 void startTimer(){ctx->Begin(disjoint.Get());ctx->End(stampA.Get());}
 void endTimer(){ctx->End(stampB.Get());ctx->End(disjoint.Get());}
 float timerResult(){ctx->Flush();
  D3D11_QUERY_DATA_TIMESTAMP_DISJOINT data{};UINT64 a=0,b=0;
  for(int i=0;i<10000;i++){HRESULT hr=ctx->GetData(disjoint.Get(),&data,sizeof(data),0);check(hr,"GPU timestamp");if(hr==S_OK)break;if(i==9999)throw std::runtime_error("GPU timestamp timeout");Sleep(1);}
  check(ctx->GetData(stampA.Get(),&a,sizeof(a),0),"timestamp start");check(ctx->GetData(stampB.Get(),&b,sizeof(b),0),"timestamp end");
  return data.Disjoint||!data.Frequency?0.f:float(double(b-a)*1000/data.Frequency);
 }
 void scan(unsigned count){
  unsigned n1=(count+255)/256,n2=(n1+255)/256;
  c.pad0=count;dispatch("ScanGroups",count,{nullptr,nullptr,&cellcounts},{nullptr,nullptr,&head,nullptr,nullptr,nullptr,&sums[0]},256);
  c.pad0=n1;dispatch("ScanGroups",n1,{nullptr,nullptr,&sums[0]},{nullptr,nullptr,&offsets[0],nullptr,nullptr,nullptr,&sums[1]},256);
  c.pad0=n2;dispatch("ScanGroups",n2,{nullptr,nullptr,&sums[1]},{nullptr,nullptr,&offsets[1],nullptr,nullptr,nullptr,&sums[2]},256);
  c.pad0=n1;dispatch("AddOffsets",n1,{nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,&offsets[1]},{nullptr,nullptr,&offsets[0]});
  c.pad0=count;dispatch("AddOffsets",count,{nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,&offsets[0]},{nullptr,nullptr,&head});
 }
 void buildGrid(Buffer& pos){
  clear(cellcounts);dispatch("CountGrid",c.N,{&pos},{nullptr,nullptr,&cellcounts});
  scan(gridCount);
  dispatch("SetGridEnd",1,{}, {nullptr,nullptr,&head});
  clear(cursor);dispatch("ScatterIndices",c.N,{&pos,nullptr,&head},{nullptr,nullptr,nullptr,&cursor,nullptr,nullptr,&next});
 }
 void reset(){c.N=unsigned(initialP.size());c.simtime=0;c.testMode=0;c.pumpPhase=0;pumpClock=0;lastSheet=0;totalSplits=totalMerges=totalEdge=0;recycled=0;current=0;
  upload(p[0],initialP.data(),c.N*16);upload(velocity,initialV.data(),c.N*16);clear(spawn);clear(stats);buildGrid(p[0]);download();}
 void setState(const float* pos,const float* vel,unsigned n){if(n>capacity||!n)throw std::runtime_error("Fixture count outside capacity");
  std::vector<F4> a(n),b(n);for(unsigned i=0;i<n;i++){a[i]={pos[3*i],pos[3*i+1],pos[3*i+2],1};b[i]={vel[3*i],vel[3*i+1],vel[3*i+2],0};}
  c.N=n;c.testMode=1;c.simtime=0;lastSheet=0;totalSplits=totalMerges=totalEdge=0;current=0;recycled=0;upload(p[0],a.data(),n*16);upload(velocity,b.data(),n*16);clear(spawn);clear(stats);buildGrid(p[0]);download();
 }
 void detectSheet(){dispatch("SheetDetect",c.N,{&p[current],nullptr,&head,&next},{&sheetInfo,&shape,nullptr,nullptr,nullptr,&stats});}
 void correctDistribution(){
  int other=(current+1)%3;writeCounter(9,0);
  dispatch("SheetDisplacement",c.N,{&p[current],nullptr,&head,&next,nullptr,nullptr,nullptr,nullptr,&shape},{&aux,nullptr,nullptr,nullptr,nullptr,&stats});
  dispatch("ApplySheetShift",c.N,{&p[current],nullptr,nullptr,nullptr,&aux},{&p[other],nullptr,nullptr,nullptr,nullptr,&stats});
  dispatch("ResampleShiftVelocity",c.N,{&p[current],&velocity,&head,&next,&p[other]},{nullptr,&rawVelocity});
  current=other;std::swap(velocity,rawVelocity);buildGrid(p[current]);
 }
 void resample(){
  // Input snapshots remain immutable while disjoint output parents are modified.
  writeCounter(11,0);int other=(current+1)%3;
  if(c.flow.x>0){
   writeCounter(10,c.N);ctx->CopyResource(p[other].data.Get(),p[current].data.Get());ctx->CopyResource(rawVelocity.data.Get(),velocity.data.Get());
   dispatch("EdgeRefine",c.N,{&p[current],&velocity},{&p[other],&rawVelocity,nullptr,nullptr,nullptr,&stats});
   unsigned count=0;readCounter(10,count);c.N=count;current=other;std::swap(velocity,rawVelocity);other=(current+1)%3;
  }
  buildGrid(p[current]);
  dispatch("MergePairs",c.N,{&p[current],&velocity,&head,&next},{nullptr,nullptr,nullptr,&partners});
  ctx->CopyResource(p[other].data.Get(),p[current].data.Get());ctx->CopyResource(rawVelocity.data.Get(),velocity.data.Get());
  dispatch("SheetMerge",c.N,{&p[current],&velocity,nullptr,nullptr,nullptr,nullptr,&partners},{&p[other],&rawVelocity,nullptr,nullptr,nullptr,&stats});
  dispatch("AliveFlags",c.N,{&p[other]},{nullptr,nullptr,&cellcounts});scan(c.N);
  dispatch("Compact",c.N,{&p[other],&rawVelocity,&head},{&p[current],&velocity,nullptr,nullptr,nullptr,&stats});
  unsigned active=0;readCounter(11,active);c.N=active;
  buildGrid(p[current]);
  dispatch("SheetDetect",c.N,{&p[current],nullptr,&head,&next},{&sheetInfo,&shape,nullptr,nullptr,nullptr,&stats});
  if(c.flow.y>0){correctDistribution();other=(current+1)%3;}
  dispatch("SheetPairs",c.N,{&p[current],&velocity,&head,&next,nullptr,nullptr,nullptr,nullptr,&sheetInfo},{nullptr,nullptr,nullptr,&partners,nullptr,&stats});
  clear(claims);writeCounter(10,c.N);
  ctx->CopyResource(p[other].data.Get(),p[current].data.Get());ctx->CopyResource(rawVelocity.data.Get(),velocity.data.Get());
  dispatch("SheetSplit",c.N,{&p[current],&velocity,&head,&next,nullptr,nullptr,&partners},{&p[other],&rawVelocity,nullptr,&claims,nullptr,&stats});
  unsigned added=0;readCounter(10,added);c.N=std::min(capacity,added);
  current=other;std::swap(velocity,rawVelocity);buildGrid(p[current]);
 }
 void writeCounter(unsigned slot,unsigned value){unbind();D3D11_BOX box{slot*4,0,0,(slot+1)*4,1,1};ctx->UpdateSubresource(stats.data.Get(),0,&box,&value,0,0);}
 void readCounter(unsigned slot,unsigned& value){unsigned values[16]={};read(stats,values,64);value=values[slot];}
 void filmtest(bool refined){
  c.N=0;c.simtime=0;c.testMode=2;current=0;testStep=0;c.sheet.x=0;c.flow.x=c.flow.y=0;
  c.nozzleWidth=refined?80:40;c.nozzleLayers=3;c.testSource={refined?.025f:.05f,refined?.25f:1.f,float(refined?48:12),0};
  std::fill(testData,testData+100,0.);clear(stats);clear(testStats);clear(spawn);buildGrid(p[0]);download();
 }
 void filmEmit(){
  if(testStep%6==0&&c.N){
   dispatch("FilmAlive",c.N,{&p[current]},{nullptr,nullptr,&cellcounts,nullptr,nullptr,&testStats});scan(c.N);
   writeCounter(11,0);int other=(current+1)%3;
   dispatch("Compact",c.N,{&p[current],&velocity,&head},{&p[other],&rawVelocity,nullptr,nullptr,nullptr,&stats});
   unsigned n=0;readCounter(11,n);c.N=n;current=other;std::swap(velocity,rawVelocity);
  }
  unsigned count=unsigned(c.testSource.z);if(c.N+count>capacity)throw std::runtime_error("Film emitter capacity exceeded");
  c.testSource.w=float(testStep);dispatch("FilmEmit",count,{}, {&p[current],&velocity,nullptr,nullptr,nullptr,&testStats});
  c.N+=count;testStep++;
 }
 void filmDownload(){
  unsigned a[192]={};read(testStats,a,sizeof(a));constexpr double kg=.125/10000.;
  for(int i=0;i<88;i++)testData[i]+=(double(a[i])-double(a[88+i]))*kg;
  for(int i=0;i<4;i++)testData[88+i]=a[176+i]*kg;
  testData[92]+=a[180]*kg;testData[93]+=a[181]*kg;testData[94]=testStep;testData[95]=double(testStep)/180;
  for(int i=0;i<4;i++)testData[96+i]=testData[92]-testData[88+i];
  if(a[183])throw std::runtime_error("Film particle escaped measurement grid or became nonfinite");
 }
 void advance(int steps,float dt,int iterations,float visc,float coh,float pump,float g){
  if(steps<1||steps>24||dt<=0||dt>.03f||iterations<0||iterations>12)throw std::runtime_error("Invalid GPU step parameters");
  if(c.testMode==2&&std::abs(dt-1.f/180)>1e-8f)throw std::runtime_error("Film test requires dt=1/180");
  auto begin=std::chrono::steady_clock::now();clear(stats);if(c.testMode==2)clear(testStats);startTimer();c.dt=dt;c.gravity=g;c.viscosity=visc;c.cohesion=coh;c.pump=pump;
  for(int k=0;k<steps;k++){
   if(c.testMode==2)filmEmit();
   dispatch("ClearSpawn",c.N,{}, {&spawn});
   pumpClock+=dt*pump;
   if(!c.testMode&&pump>0&&pumpClock>=c.d/1.05){pumpClock-=c.d/1.05;c.pumpPhase++;
    // Stats[8] is reset independently; cumulative pump count is Stats[5].
    unsigned zero=0;D3D11_BOX box{8*4,0,0,9*4,1,1};ctx->UpdateSubresource(stats.data.Get(),0,&box,&zero,0,0);
    dispatch("Collect",c.N,{&p[current]}, {nullptr,nullptr,nullptr,nullptr,nullptr,&stats,&drain});
    dispatch("Inject",c.nozzleWidth*c.nozzleLayers,{&p[current],nullptr,&head,&next,nullptr,nullptr,&drain}, {&spawn,nullptr,nullptr,nullptr,nullptr,&stats});
   }
   int original=current,qa=(current+1)%3,qb=(current+2)%3;
   dispatch("Predict",c.N,{&p[original],&velocity,nullptr,nullptr,nullptr,nullptr,nullptr,&spawn},{&p[qa],&reference[0]});
   buildGrid(p[qa]);
   dispatch("GatherSorted",c.N,{&p[qa],&reference[0],nullptr,&next},{&p[qb],&reference[1]});std::swap(qa,qb);
   dispatch("IdentityIndices",c.N,{}, {nullptr,nullptr,nullptr,&next});
   for(int it=0;it<iterations;it++){
    dispatch("Lambda",c.N,{&p[qa],nullptr,&head,&next}, {&aux});
    dispatch("Correct",c.N,{&p[qa],&reference[1],&head,&next,&aux},{&p[qb]});std::swap(qa,qb);
   }
   dispatch("Velocity",c.N,{&p[qa],&reference[1]},{&rawVelocity});
   dispatch("Finish",c.N,{&p[qa],&rawVelocity,&head,&next},{&velocity});current=qa;c.simtime+=dt;
   if(c.testMode==2)dispatch("FilmCrossings",c.N,{&p[current],nullptr,nullptr,nullptr,&reference[1]},{nullptr,nullptr,nullptr,nullptr,nullptr,&testStats});
   if(c.sheet.x>0&&c.simtime-lastSheet>=.022f){c.flow.z=c.simtime-lastSheet;resample();lastSheet=c.simtime;}
  }
  buildGrid(p[current]);dispatch("Diagnose",c.N,{&p[current],&velocity,&head,&next},{nullptr,nullptr,nullptr,nullptr,nullptr,&stats});
  if(c.testMode==2){dispatch("FilmInventory",c.N,{&p[current]},{nullptr,nullptr,nullptr,nullptr,nullptr,&testStats});filmDownload();}
  endTimer();download();timing[0]=timerResult();metrics[7]=timing[0];timing[1]=std::chrono::duration<float,std::milli>(std::chrono::steady_clock::now()-begin).count();
 }
 void download(){hostP.resize(c.N);hostV.resize(c.N);positions.resize(c.N*3);velocities.resize(c.N*3);radii.resize(c.N);
  unsigned s[16]={};queueRead(p[current],c.N*16);queueRead(velocity,c.N*16);queueRead(stats,64);
  mapRead(p[current],hostP.data(),c.N*16);mapRead(velocity,hostV.data(),c.N*16);mapRead(stats,s,64);recycled+=s[5];
  for(unsigned i=0;i<c.N;i++){positions[3*i]=hostP[i].x;positions[3*i+1]=hostP[i].y;positions[3*i+2]=hostP[i].z;
   velocities[3*i]=hostV[i].x;velocities[3*i+1]=hostV[i].y;velocities[3*i+2]=hostV[i].z;radii[i]=hostV[i].w;}
  totalEdge+=s[0];flowMetrics[0]=float(totalEdge);flowMetrics[1]=float(s[1]);
  float rawShift=0;std::memcpy(&rawShift,&s[9],4);flowMetrics[2]=std::min(rawShift,c.flow.w*c.d);
  totalSplits+=s[12];totalMerges+=s[13];double mass=0;float minmass=1e9f;
  for(auto a:hostP){mass+=a.w;minmass=std::min(minmass,a.w);}
  sheetMetrics[0]=float(mass);sheetMetrics[1]=float(totalSplits);sheetMetrics[2]=float(totalMerges);
  sheetMetrics[3]=float(capacity);sheetMetrics[4]=minmass;sheetMetrics[5]=float(s[14]);sheetMetrics[6]=float(s[15]);sheetMetrics[7]=float(s[12]);
  float maxrho=0,maxspeed=0;std::memcpy(&maxrho,&s[3],4);std::memcpy(&maxspeed,&s[7],4);
  metrics[0]=std::sqrt(double(s[2])/1000000/std::max(1u,c.N));metrics[1]=maxrho;metrics[2]=0;metrics[3]=maxspeed;
  metrics[4]=float(s[4]);metrics[5]=float(recycled);metrics[6]=c.simtime;metrics[7]=timing[0];
  if(s[6])throw std::runtime_error("Nonfinite particle state detected on GPU");
 }
 void surface(float resolution){
  if(resolution<.035f||resolution>.15f)throw std::runtime_error("Surface raster outside .035 .. .15 m");
  auto begin=std::chrono::steady_clock::now();c.voxel=resolution;c.sx=unsigned(5.9f/resolution)+2;c.sy=unsigned(6.4f/resolution)+2;c.sz=unsigned(6.42f/resolution)+2;
  unsigned count=c.sx*c.sy*c.sz;
  if(count!=surfaceCount){field=buffer(count,4);anisoField=buffer(count,4);filmField=buffer(count,4);cells=buffer(count,4);surfaceCount=count;}
  clear(stats);startTimer();
  dispatch("DensityField",count,{&p[current],nullptr,&head,&next},{nullptr,nullptr,nullptr,nullptr,&field});
  Buffer* selectedField=&field;
  if(c.aniso.x>0||c.film.x>0){
   clear(shapeMask);clear(filmMask);
   dispatch("Anisotropy",c.N,{&p[current],nullptr,&head,&next},{&shape,&filmShape,&filmMask,&shapeMask});
   dispatch("AnisotropicField",count,{&p[current],nullptr,&head,&next,nullptr,&field,nullptr,nullptr,&shape,&shapeMask},{nullptr,nullptr,nullptr,nullptr,&anisoField});
   selectedField=&anisoField;
   if(c.film.x>0){
    dispatch("ThinFilmField",count,{&p[current],nullptr,&head,&next,nullptr,selectedField,nullptr,nullptr,nullptr,nullptr,&filmShape,&filmMask},{nullptr,nullptr,nullptr,nullptr,&filmField});
    selectedField=&filmField;
   }
   dispatch("DropletVisibility",c.N,{&p[current],&velocity,nullptr,nullptr,nullptr,selectedField,nullptr,nullptr,&shape,nullptr,&filmShape},{nullptr,nullptr,nullptr,nullptr,&renderRadii});
  }
  dispatch("SurfaceVertices",count,{nullptr,nullptr,nullptr,nullptr,nullptr,selectedField},{&meshpos[0],nullptr,nullptr,nullptr,nullptr,&stats,&cells});
  float cohesion=c.cohesion;c.cohesion=.35f;
  dispatch("SmoothSurface",c.maxVertices,{&meshpos[0],nullptr,nullptr,nullptr,nullptr,nullptr,&cells},{&meshpos[1],nullptr,nullptr,nullptr,nullptr,&stats});
  c.cohesion=-.37f;
  dispatch("SmoothSurface",c.maxVertices,{&meshpos[1],nullptr,nullptr,nullptr,nullptr,nullptr,&cells},{&meshpos[0],nullptr,nullptr,nullptr,nullptr,&stats});c.cohesion=cohesion;
  Buffer* finalMesh=&meshpos[0];
  if(c.film.x>0){
   dispatch("ProjectThinFilm",c.maxVertices,{&meshpos[0],nullptr,&head,&next,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,&filmShape,&filmMask},{&meshpos[1],nullptr,nullptr,nullptr,nullptr,&stats});
   finalMesh=&meshpos[1];
  }
  dispatch("SurfaceFaces",count,{nullptr,nullptr,nullptr,nullptr,nullptr,selectedField,&cells},{nullptr,nullptr,nullptr,nullptr,nullptr,&stats,nullptr,&meshfaces});
  endTimer();unsigned s[16]={};read(stats,s,64);timing[2]=timerResult();
  if(s[9]||s[0]>c.maxVertices||s[1]>c.maxFaces)throw std::runtime_error("GPU surface capacity exceeded");
  std::vector<F4> xyz(s[0]);vertices.resize(s[0]*3);faces.resize(s[1]*4);
  queueRead(*finalMesh,s[0]*16);queueRead(meshfaces,s[1]*16);
  if(c.aniso.x>0||c.film.x>0)queueRead(renderRadii,c.N*4);
  mapRead(*finalMesh,xyz.data(),s[0]*16);mapRead(meshfaces,faces.data(),s[1]*16);
  if(c.aniso.x>0||c.film.x>0)mapRead(renderRadii,radii.data(),c.N*4);
  else for(unsigned i=0;i<c.N;i++)radii[i]=hostV[i].w;
  for(unsigned i=0;i<s[0];i++){vertices[3*i]=xyz[i].x;vertices[3*i+1]=xyz[i].y;vertices[3*i+2]=xyz[i].z;}
  timing[3]=std::chrono::duration<float,std::milli>(std::chrono::steady_clock::now()-begin).count();
 }
};
API const char* gpu_error(){return lastError.c_str();}
API void* gpu_create(float d,const char* path){try{lastError.clear();return new GPU(d,path);}catch(const std::exception& e){lastError=e.what();return nullptr;}}
API void gpu_destroy(void* s){delete static_cast<GPU*>(s);}
API const char* gpu_adapter(void* s){return static_cast<GPU*>(s)->adapter.c_str();}
API int gpu_count(void* s){return int(static_cast<GPU*>(s)->c.N);}
API int gpu_advance(void* s,int steps,float dt,int it,float visc,float coh,float pump,float gravity){try{static_cast<GPU*>(s)->advance(steps,dt,it,visc,coh,pump,gravity);return 1;}catch(const std::exception& e){lastError=e.what();return 0;}}
API int gpu_reset(void* s){try{static_cast<GPU*>(s)->reset();return 1;}catch(const std::exception& e){lastError=e.what();return 0;}}
API int gpu_set_state(void* s,const float* p,const float* v,int n){try{static_cast<GPU*>(s)->setState(p,v,n);return 1;}catch(const std::exception& e){lastError=e.what();return 0;}}
API int gpu_surface(void* s,float resolution){try{static_cast<GPU*>(s)->surface(resolution);return 1;}catch(const std::exception& e){lastError=e.what();return 0;}}
API void gpu_sheetflow(void* s,int edge,float correction){auto* g=static_cast<GPU*>(s);g->c.flow.x=edge?1.f:0.f;g->c.flow.y=std::clamp(correction,0.f,1.f);}
API const float* gpu_flow_metrics(void* s){return static_cast<GPU*>(s)->flowMetrics;}
API int gpu_correct_sheet(void* s){try{auto* g=static_cast<GPU*>(s);g->clear(g->stats);g->buildGrid(g->p[g->current]);g->detectSheet();g->correctDistribution();g->download();return 1;}catch(const std::exception& e){lastError=e.what();return 0;}}
API void gpu_sheets(void* s,int enabled){static_cast<GPU*>(s)->c.sheet.x=enabled?1.f:0.f;}
API int gpu_resample(void* s){try{auto* g=static_cast<GPU*>(s);g->clear(g->stats);g->resample();g->download();return 1;}catch(const std::exception& e){lastError=e.what();return 0;}}
API const float* gpu_sheet_metrics(void* s){return static_cast<GPU*>(s)->sheetMetrics;}
API const float* gpu_masses(void* s){auto* g=static_cast<GPU*>(s);static thread_local std::vector<float> mass;mass.resize(g->c.N);for(unsigned i=0;i<g->c.N;i++)mass[i]=g->hostP[i].w;return mass.data();}
API int gpu_set_masses(void* s,const float* mass){try{auto* g=static_cast<GPU*>(s);for(unsigned i=0;i<g->c.N;i++){if(!(mass[i]>0)||!std::isfinite(mass[i]))throw std::runtime_error("Invalid mass");g->hostP[i].w=mass[i];}g->upload(g->p[g->current],g->hostP.data(),g->c.N*16);g->clear(g->stats);g->download();return 1;}catch(const std::exception& e){lastError=e.what();return 0;}}
API void gpu_thinfilm(void* s,int enabled,float thickness){auto* g=static_cast<GPU*>(s);g->c.film.x=enabled?1.f:0.f;g->c.film.y=std::clamp(thickness,.004f,.05f);}
API const float* gpu_film_shapes(void* s){try{auto* g=static_cast<GPU*>(s);g->hostShapes.resize(g->c.N*4);g->read(g->filmShape,g->hostShapes.data(),g->c.N*64);return reinterpret_cast<float*>(g->hostShapes.data());}catch(const std::exception& e){lastError=e.what();return nullptr;}}
API void gpu_anisotropy(void* s,float strength){static_cast<GPU*>(s)->c.aniso.x=std::clamp(strength,0.f,1.f);}
API const float* gpu_shapes(void* s){try{auto* g=static_cast<GPU*>(s);g->hostShapes.resize(g->c.N*4);g->read(g->shape,g->hostShapes.data(),g->c.N*64);return reinterpret_cast<float*>(g->hostShapes.data());}catch(const std::exception& e){lastError=e.what();return nullptr;}}
API const float* gpu_positions(void* s){return static_cast<GPU*>(s)->positions.data();}
API const float* gpu_velocities(void* s){return static_cast<GPU*>(s)->velocities.data();}
API const float* gpu_radii(void* s){return static_cast<GPU*>(s)->radii.data();}
API const float* gpu_metrics(void* s){return static_cast<GPU*>(s)->metrics;}
API const float* gpu_timings(void* s){return static_cast<GPU*>(s)->timing;}
API int gpu_vertex_count(void* s){return int(static_cast<GPU*>(s)->vertices.size()/3);}
API int gpu_face_count(void* s){return int(static_cast<GPU*>(s)->faces.size()/4);}
API const float* gpu_vertices(void* s){return static_cast<GPU*>(s)->vertices.data();}
API const int* gpu_faces(void* s){return static_cast<GPU*>(s)->faces.data();}

API int gpu_filmtest(void* s,int refined){try{static_cast<GPU*>(s)->filmtest(refined!=0);return 1;}catch(const std::exception& e){lastError=e.what();return 0;}}
API const double* gpu_filmtest_data(void* s){return static_cast<GPU*>(s)->testData;}
