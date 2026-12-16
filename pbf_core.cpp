// Own CPU Position Based Fluids solver. Macklin & Mueller, SIGGRAPH 2013.
// Python/ctypes interface; no Blender or third-party fluid library dependency.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <omp.h>
#define API extern "C" __declspec(dllexport)
constexpr float PI=3.14159265358979323846f;
struct V { float x=0,y=0,z=0; V operator+(V b)const{return{x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return{x-b.x,y-b.y,z-b.z};} V operator*(float s)const{return{x*s,y*s,z*s};}
 V& operator+=(V b){x+=b.x;y+=b.y;z+=b.z;return *this;} };
float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
V cross(V a,V b){return{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
struct Box { V lo,hi; };
struct Solver {
 float d,h,massvol,poly,spiky,rest=1,simtime=0,pumpclock=0;
 std::vector<V> p,v,q,delta,newv; std::vector<float> rho,lambda,radii;
 std::vector<std::vector<int>> neighbors;
 std::vector<int> head,next;
 int nx=0,ny=0,nz=0,pumprow=0; V origin{-3.2f,-3.3f,-.5f};
 float metrics[8]={}; int recycled=0; bool test=false;
 std::vector<float> meshverts,field; std::vector<int> meshfaces;
 std::array<Box,4> boxes{{
  {{-1.20f,.62f,3.79f},{1.20f,3.03f,4.155f}},
  {{-1.325f,.62f,4.0f},{-1.075f,3.05f,4.68f}},
  {{1.075f,.62f,4.0f},{1.325f,3.05f,4.68f}},
  {{-1.325f,2.99f,4.0f},{1.325f,3.16f,4.68f}}
 }};
 Solver(float spacing):d(spacing),h(2*spacing),massvol(spacing*spacing*spacing){
  poly=315/(64*PI*std::pow(h,9))*massvol;
  spiky=-45/(PI*std::pow(h,6))*massvol;
  nx=int(6.4f/h)+2;ny=int(6.8f/h)+2;nz=int(5.7f/h)+2;
  head.resize(nx*ny*nz);
  // Calibrate the rest density against an infinite cubic particle lattice.
  rest=0;
  for(int z=-2;z<=2;z++)for(int y=-2;y<=2;y++)for(int x=-2;x<=2;x++)
   rest+=weight((x*x+y*y+z*z)*d*d);
  reset();
 }
 float weight(float r2)const{float a=std::max(0.f,h*h-r2);return poly*a*a*a;}
 V grad(V r,float len)const { return len>1.e-6f&&len<h ? r*(spiky*(h-len)*(h-len)/len/rest):V{}; }
 void resize(){size_t n=p.size();v.resize(n);q.resize(n);delta.resize(n);newv.resize(n);
  rho.resize(n);lambda.resize(n);radii.resize(n);neighbors.resize(n);next.resize(n);
  for(auto& a:neighbors)a.reserve(80);}
 void reset(){p.clear();v.clear();test=false;simtime=pumpclock=0;recycled=pumprow=0;
  for(float z=-.12f;z<.12f;z+=d)for(float y=-2.62f;y<1.50f;y+=d)
   for(float x=-2.55f;x<2.59f;x+=d){p.push_back({x,y,z});v.push_back({});}
  for(float z=4.21f;z<4.47f;z+=d)for(float y=.70f;y<2.92f;y+=d)
   for(float x=-.99f;x<1.01f;x+=d){p.push_back({x,y,z});v.push_back({0,-1.0f,0});}
  resize();q=p;
 }
 void state(const float* pos,const float* vel,int count){p.resize(count);v.resize(count);
  std::copy(pos,pos+3*count,reinterpret_cast<float*>(p.data()));
  std::copy(vel,vel+3*count,reinterpret_cast<float*>(v.data()));
  resize();q=p;test=true;simtime=0;recycled=0;}
 int cell(V a)const{int x=int(std::floor((a.x-origin.x)/h)),y=int(std::floor((a.y-origin.y)/h)),z=int(std::floor((a.z-origin.z)/h));
  x=std::clamp(x,1,nx-2);y=std::clamp(y,1,ny-2);z=std::clamp(z,1,nz-2);return(z*ny+y)*nx+x;}
 void search(){std::fill(head.begin(),head.end(),-1);
  for(int i=0;i<int(q.size());i++){int c=cell(q[i]);next[i]=head[c];head[c]=i;}
  #pragma omp parallel for schedule(static)
  for(int i=0;i<int(q.size());i++){auto& ns=neighbors[i];ns.clear();int c=cell(q[i]);
   // Skin permits position changes during Jacobi iterations without losing immediate neighbors.
   for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++)
    for(int j=head[c+(z*ny+y)*nx+x];j>=0;j=next[j])
     if(j!=i&&dot(q[i]-q[j],q[i]-q[j])<h*h*1.21f)ns.push_back(j);
  }
 }
 V collide(V a,V old)const{
  float r=d*.40f;
  a.x=std::clamp(a.x,-2.67f+r,2.67f-r);
  a.y=std::clamp(a.y,-2.78f+r,3.18f-r);
  a.z=std::max(a.z,-.175f+r);
  // Lower basin walls. Upper water/falling water are not projected into a heightfield.
  if(a.z<.32f+r) a.y=std::min(a.y,1.59f-r);
  for(auto b:boxes){V lo=b.lo-V{r,r,r},hi=b.hi+V{r,r,r};
   if(a.x>lo.x&&a.x<hi.x&&a.y>lo.y&&a.y<hi.y&&a.z>lo.z&&a.z<hi.z){
    // Continuous top crossing prevents tunnelling through the upper platform.
    if(old.z>=hi.z&&a.z<hi.z){a.z=hi.z;continue;}
    float ds[6]={a.x-lo.x,hi.x-a.x,a.y-lo.y,hi.y-a.y,a.z-lo.z,hi.z-a.z};
    int k=int(std::min_element(ds,ds+6)-ds);
    if(k==0)a.x=lo.x;if(k==1)a.x=hi.x;if(k==2)a.y=lo.y;
    if(k==3)a.y=hi.y;if(k==4)a.z=lo.z;if(k==5)a.z=hi.z;
   }
  }return a;
 }
 void density(){
  #pragma omp parallel for schedule(static)
  for(int i=0;i<int(p.size());i++){float sum=weight(0);for(int j:neighbors[i])sum+=weight(dot(q[i]-q[j],q[i]-q[j]));rho[i]=sum/rest;}
 }
 void pressure(float cohesion){
  #pragma omp parallel for schedule(static)
  for(int i=0;i<int(p.size());i++){float sum=weight(0),g2=0;V gi{};
   for(int j:neighbors[i]){V r=q[i]-q[j];float r2=dot(r,r);sum+=weight(r2);V g=grad(r,std::sqrt(r2));gi+=g;g2+=dot(g,g);}
   rho[i]=sum/rest;
   // Free-surface negative constraint is bounded; cohesion remains an artistic approximation.
   float C=std::max(rho[i]-1,-.025f*cohesion);
   lambda[i]=-C/(g2+dot(gi,gi)+.02f/(h*h));
  }
  float wq=weight(.09f*h*h);
  #pragma omp parallel for schedule(static)
  for(int i=0;i<int(p.size());i++){V dp{};
   for(int j:neighbors[i]){V r=q[i]-q[j];float r2=dot(r,r),len=std::sqrt(r2);
    float w=weight(r2)/wq;float corr=-.00015f*d*d*w*w*w*w;
    dp+=grad(r,len)*(lambda[i]+lambda[j]+corr);
   }
   float len=std::sqrt(dot(dp,dp));if(len>d*.25f)dp=dp*(d*.25f/len);
   delta[i]=dp;
  }
  #pragma omp parallel for schedule(static)
  for(int i=0;i<int(p.size());i++)q[i]=collide(q[i]+delta[i],p[i]);
 }
 void pump(float dt,float speed){
  if(test||speed<=0)return;
  pumpclock+=dt*speed;
  const float period=d/1.05f;
  if(pumpclock<period)return;
  pumpclock-=period;
  // One transverse row of equal-mass particles is returned from the remote lower basin.
  std::vector<int> candidates;
  for(int i=0;i<int(p.size());i++)if(p[i].z<.22f&&p[i].y< -1.65f)candidates.push_back(i);
  int slot=0;
  for(int layer=0;layer<3;layer++)for(float x=-.99f;x<1.01f;x+=d){
   if(slot>=int(candidates.size()))break;
   V nozzle{x,2.91f,4.21f+layer*d};bool occupied=false;
   for(V a:p)if(a.z>4.f&&dot(a-nozzle,a-nozzle)<d*d*.85f){occupied=true;break;}
   if(occupied)continue; // Do not insert overlapping particles and inject spurious pressure energy.
   int k=slot+(slot*97+pumprow*61)%(int(candidates.size())-slot);
   std::swap(candidates[slot],candidates[k]);int i=candidates[slot];
   p[i]=nozzle;v[i]={0,-1.05f,0};slot++;recycled++;
  }pumprow++;
 }
 void step(float dt,int iterations,float viscosity,float cohesion,float pump_speed,float gravity){
  auto start=std::chrono::steady_clock::now();pump(dt,pump_speed);
  #pragma omp parallel for schedule(static)
  for(int i=0;i<int(p.size());i++){v[i].z-=gravity*dt;q[i]=collide(p[i]+v[i]*dt,p[i]);}
  search();density();float before=0;for(float r:rho)before+=std::max(0.f,r-1)*std::max(0.f,r-1);
  for(int k=0;k<iterations;k++)pressure(cohesion);
  density();
  #pragma omp parallel for schedule(static)
  for(int i=0;i<int(p.size());i++)v[i]=(q[i]-p[i])*(1/dt);
  #pragma omp parallel for schedule(static)
  for(int i=0;i<int(p.size());i++){V dv{};int close=0;
   for(int j:neighbors[i]){float r2=dot(q[i]-q[j],q[i]-q[j]);float w=weight(r2)/rest;
    dv+=(v[j]-v[i])*w;if(r2<h*h*.64f)close++;}
   newv[i]=v[i]+dv*viscosity;
   radii[i]=close<5 ? d*.43f:0;
  }
  p.swap(q);v.swap(newv);simtime+=dt;
  float rms=0,maxrho=0,maxspeed=0;int falling=0;
  for(int i=0;i<int(p.size());i++){float c=std::max(0.f,rho[i]-1);rms+=c*c;maxrho=std::max(maxrho,rho[i]);
   maxspeed=std::max(maxspeed,std::sqrt(dot(v[i],v[i])));if(p[i].z>.4f&&p[i].z<3.9f)falling++;}
  metrics[0]=std::sqrt(rms/std::max(size_t(1),p.size()));metrics[1]=maxrho;
  metrics[2]=std::sqrt(before/std::max(size_t(1),p.size()));metrics[3]=maxspeed;
  metrics[4]=float(falling);metrics[5]=float(recycled);metrics[6]=simtime;
  metrics[7]=std::chrono::duration<float,std::milli>(std::chrono::steady_clock::now()-start).count();
 }
 void surface(float cellsize){
  float ztop=4.9f;for(V a:p)ztop=std::max(ztop,a.z+d*1.6f+cellsize);
  V base{-2.95f,-3.05f,-.42f};int gx=int(5.9f/cellsize)+2,gy=int(6.4f/cellsize)+2,gz=int((ztop-base.z)/cellsize)+2;
  field.assign(gx*gy*gz,0);meshverts.clear();meshfaces.clear();
  const float R=d*2.f,R2=R*R,scale=315/(64*PI*R*R*R)*massvol/rest,iso=.42f;
  for(int i=0;i<int(p.size());i++){
   V a=p[i];int x0=std::max(0,int((a.x-R-base.x)/cellsize)),x1=std::min(gx-1,int((a.x+R-base.x)/cellsize)+1);
   int y0=std::max(0,int((a.y-R-base.y)/cellsize)),y1=std::min(gy-1,int((a.y+R-base.y)/cellsize)+1);
   int z0=std::max(0,int((a.z-R-base.z)/cellsize)),z1=std::min(gz-1,int((a.z+R-base.z)/cellsize)+1);
   for(int z=z0;z<=z1;z++)for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
    V r=V{base.x+x*cellsize,base.y+y*cellsize,base.z+z*cellsize}-a;
    float w=std::max(0.f,1-dot(r,r)/R2);field[(z*gy+y)*gx+x]+=scale*w*w*w;
   }
  }
  const int offsets[8]={0,1,gx+1,gx,gx*gy,gx*gy+1,gx*gy+gx+1,gx*gy+gx};
  const int edges[12][2]={{0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}};
  const V corner[8]={{0,0,0},{1,0,0},{1,1,0},{0,1,0},{0,0,1},{1,0,1},{1,1,1},{0,1,1}};
  const int facecorners[6][4]={{0,1,2,3},{4,5,6,7},{0,1,5,4},{1,2,6,5},{2,3,7,6},{3,0,4,7}};
  const int faceedges[6][4]={{0,1,2,3},{4,5,6,7},{0,9,4,8},{1,10,5,9},{2,11,6,10},{3,8,7,11}};
  // Surface nets with separate vertices for disconnected boundary loops in ambiguous cells.
  std::vector<int> cellverts(field.size(),-1);
  std::vector<std::array<int,12>> patches;
  for(int z=0;z<gz-1;z++)for(int y=0;y<gy-1;y++)for(int x=0;x<gx-1;x++){
   int root=(z*gy+y)*gx+x;int cube[8];bool low=false,high=false;
   for(int k=0;k<8;k++){cube[k]=root+offsets[k];if(field[cube[k]]<iso)low=true;else high=true;}
   if(!low||!high)continue;
   int parent[12];bool crossing[12];V intersections[12];
   for(int e=0;e<12;e++){parent[e]=e;int a=edges[e][0],b=edges[e][1];float fa=field[cube[a]],fb=field[cube[b]];
    crossing[e]=(fa<iso)!=(fb<iso);
    if(crossing[e]){float t=(iso-fa)/(fb-fa);intersections[e]=corner[a]+(corner[b]-corner[a])*t;}
   }
   auto find=[&](int a){while(parent[a]!=a)a=parent[a];return a;};
   auto join=[&](int a,int b){parent[find(a)]=find(b);};
   for(int f=0;f<6;f++){int crossed[4],n=0;float center=0;
    for(int k=0;k<4;k++){int e=faceedges[f][k];if(crossing[e])crossed[n++]=e;center+=field[cube[facecorners[f][k]]];}
    if(n==2)join(crossed[0],crossed[1]);
    else if(n==4)for(int k=0;k<4;k++)if((field[cube[facecorners[f][k]]]>=iso)!=(center*.25f>=iso))
     join(faceedges[f][(k+3)%4],faceedges[f][k]);
   }
   V sums[12];int counts[12]={},ids[12];std::fill(ids,ids+12,-1);
   for(int e=0;e<12;e++)if(crossing[e]){int k=find(e);sums[k]+=intersections[e];counts[k]++;}
   for(int k=0;k<12;k++)if(counts[k]){V a=base+(V{float(x),float(y),float(z)}+sums[k]*(1.f/counts[k]))*cellsize;
    ids[k]=int(meshverts.size()/3);meshverts.insert(meshverts.end(),{a.x,a.y,a.z});}
   std::array<int,12> patch;patch.fill(-1);
   for(int e=0;e<12;e++)if(crossing[e])patch[e]=ids[find(e)];
   cellverts[root]=int(patches.size());patches.push_back(patch);
  }
  auto vertex=[&](int cell,int edge){return cellverts[cell]<0?-1:patches[cellverts[cell]][edge];};
  auto quad=[&](int a,int b,int c,int e,bool positive){
   if(a<0||b<0||c<0||e<0)return;if(!positive)std::swap(b,e);
   meshfaces.insert(meshfaces.end(),{a,b,c,a,c,e});};
  for(int z=1;z<gz-1;z++)for(int y=1;y<gy-1;y++)for(int x=1;x<gx-1;x++){
   int a=(z*gy+y)*gx+x;bool inside=field[a]>=iso;
   if(inside!=(field[a+1]>=iso))quad(vertex(a,0),vertex(a-gx,2),vertex(a-gx-gx*gy,6),vertex(a-gx*gy,4),inside);
   if(inside!=(field[a+gx]>=iso))quad(vertex(a,3),vertex(a-gx*gy,7),vertex(a-1-gx*gy,5),vertex(a-1,1),inside);
   if(inside!=(field[a+gx*gy]>=iso))quad(vertex(a,8),vertex(a-1,9),vertex(a-1-gx,10),vertex(a-gx,11),inside);
  }
  // Split disconnected vertex fans. Rare saddle cells can otherwise share an edge
  // between two surface patches even after separating their cell boundary loops.
  struct Incidence {int first=-1,second=-1,count=0;};
  std::unordered_map<uint64_t,Incidence> incidences;incidences.reserve(meshfaces.size());
  std::vector<int> fans(meshfaces.size());
  auto nextcorner=[](int a){return(a/3)*3+(a+1)%3;};
  for(int a=0;a<int(meshfaces.size());a++){
   fans[a]=a;int i=meshfaces[a],j=meshfaces[nextcorner(a)];if(i>j)std::swap(i,j);
   auto& edge=incidences[(uint64_t(i)<<32)|uint32_t(j)];
   if(edge.count==0)edge.first=a;else if(edge.count==1)edge.second=a;edge.count++;
  }
  auto findfan=[&](int a){while(fans[a]!=a){fans[a]=fans[fans[a]];a=fans[a];}return a;};
  for(auto& item:incidences)if(item.second.count==2){int a=item.second.first,b=item.second.second;
   int aa=nextcorner(a),bb=nextcorner(b);
   if(meshfaces[a]==meshfaces[b]){fans[findfan(a)]=findfan(b);fans[findfan(aa)]=findfan(bb);}
   else{fans[findfan(a)]=findfan(bb);fans[findfan(aa)]=findfan(b);}
  }
  std::vector<int> fanids(meshfaces.size(),-1),used(meshverts.size()/3,-1);
  for(int a=0;a<int(meshfaces.size());a++){int root=findfan(a),old=meshfaces[a];
   if(fanids[root]<0){if(used[old]<0){fanids[root]=old;used[old]=root;}
    else{fanids[root]=int(meshverts.size()/3);float xx=meshverts[3*old],yy=meshverts[3*old+1],zz=meshverts[3*old+2];
     meshverts.insert(meshverts.end(),{xx,yy,zz});}}
   meshfaces[a]=fanids[root];
  }
  // A light Taubin pass smooths sampling noise in the displayed surface only.
  int nv=int(meshverts.size()/3);std::vector<V> sum(nv);std::vector<int> count(nv);
  for(float amount:{.45f,-.47f}){
   std::fill(sum.begin(),sum.end(),V{});std::fill(count.begin(),count.end(),0);
   auto pos=[&](int i){return V{meshverts[3*i],meshverts[3*i+1],meshverts[3*i+2]};};
   for(size_t t=0;t<meshfaces.size();t+=3){int a=meshfaces[t],b=meshfaces[t+1],c=meshfaces[t+2];
    sum[a]+=pos(b)+pos(c);sum[b]+=pos(a)+pos(c);sum[c]+=pos(a)+pos(b);count[a]+=2;count[b]+=2;count[c]+=2;}
   for(int i=0;i<nv;i++)if(count[i]){V a=pos(i);a+=(sum[i]*(1.f/count[i])-a)*amount;
    meshverts[3*i]=a.x;meshverts[3*i+1]=a.y;meshverts[3*i+2]=a.z;}
  }
 }
};
API void* pbf_create(float d){omp_set_num_threads(4);return new Solver(d);}
API void pbf_destroy(void* s){delete static_cast<Solver*>(s);}
API int pbf_count(void* s){return int(static_cast<Solver*>(s)->p.size());}
API const float* pbf_positions(void* s){return reinterpret_cast<float*>(static_cast<Solver*>(s)->p.data());}
API const float* pbf_velocities(void* s){return reinterpret_cast<float*>(static_cast<Solver*>(s)->v.data());}
API const float* pbf_radii(void* s){return static_cast<Solver*>(s)->radii.data();}
API const float* pbf_metrics(void* s){return static_cast<Solver*>(s)->metrics;}
API void pbf_reset(void* s){static_cast<Solver*>(s)->reset();}
API void pbf_set_state(void* s,const float* p,const float* v,int n){static_cast<Solver*>(s)->state(p,v,n);}
API void pbf_step(void* s,float dt,int it,float visc,float coh,float pump,float gravity){static_cast<Solver*>(s)->step(dt,it,visc,coh,pump,gravity);}
API void pbf_surface(void* s,float resolution){static_cast<Solver*>(s)->surface(resolution);}
API int pbf_vertex_count(void* s){return int(static_cast<Solver*>(s)->meshverts.size()/3);}
API int pbf_face_count(void* s){return int(static_cast<Solver*>(s)->meshfaces.size()/3);}
API const float* pbf_vertices(void* s){return static_cast<Solver*>(s)->meshverts.data();}
API const int* pbf_faces(void* s){return static_cast<Solver*>(s)->meshfaces.data();}
