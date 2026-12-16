// Own DirectCompute PBF solver. Positions, neighbors and constraints remain on GPU.
cbuffer Params : register(b0) {
 uint N, nx, ny, nz;
 float d, h, poly, spiky;
 float rest, dt, gravity, viscosity;
 float cohesion, simtime, pump, voxel;
 uint sx, sy, sz, maxVertices;
 uint maxFaces, pumpEvent, nozzleWidth, nozzleLayers;
 float4 origin;
 float4 surfOrigin;
 uint pumpPhase, testMode, pad0, pad1;
 float4 sheet; // enabled, capacity, minimum source mass, reserved
 float4 film; // enabled, minimum display thickness, minimum neighborhood, reserved
 float4 flow; // proactive rim refinement, correction strength, redistribution dt, shift cap/d
 float4 aniso; // strength, maximum eigenvalue ratio, minimum neighborhood, center smoothing
};
StructuredBuffer<float4> P : register(t0);
StructuredBuffer<float4> V : register(t1);
StructuredBuffer<int> Head : register(t2);
StructuredBuffer<int> Next : register(t3);
StructuredBuffer<float4> Aux : register(t4);
StructuredBuffer<float> Field : register(t5);
StructuredBuffer<int> Cells : register(t6);
StructuredBuffer<float4> Spawn : register(t7);
StructuredBuffer<float4> Shape : register(t8); // center and three inverse-axis matrix rows per particle
StructuredBuffer<int> ShapeMask : register(t9);
StructuredBuffer<float4> FilmShape : register(t10); // center, normal/thickness, two tangent axes/radii
StructuredBuffer<int> FilmMask : register(t11);
RWStructuredBuffer<float4> Out : register(u0);
RWStructuredBuffer<float4> OutV : register(u1);
RWStructuredBuffer<int> OutHead : register(u2);
RWStructuredBuffer<int> OutNext : register(u3);
RWStructuredBuffer<float> OutField : register(u4);
RWStructuredBuffer<uint> Stats : register(u5);
RWStructuredBuffer<int> OutCells : register(u6);
RWStructuredBuffer<uint4> OutFaces : register(u7);

float weight(float r2) { float a=max(0,h*h-r2);return poly*a*a*a/rest; }
float3 grad(float3 r) {float len=length(r);return len>1e-7&&len<h ? r*(spiky*(h-len)*(h-len)/len/rest):0;}
int3 grid(float3 a){return clamp(int3(floor((a-origin.xyz)/h)),1,int3(nx,ny,nz)-2);}
int address(int3 a){return (a.z*ny+a.y)*nx+a.x;}
float3 box(float3 a,float3 old,float3 lower,float3 upper){
 float3 lo=lower-d*.4,hi=upper+d*.4;
 if(all(a>lo)&&all(a<hi)) {
  if(old.z>=hi.z&&a.z<hi.z){a.z=hi.z;return a;}
  float3 da=a-lo,db=hi-a;float best=da.x;int side=0;
  if(db.x<best){best=db.x;side=1;}if(da.y<best){best=da.y;side=2;}
  if(db.y<best){best=db.y;side=3;}if(da.z<best){best=da.z;side=4;}if(db.z<best)side=5;
  if(side==0)a.x=lo.x;if(side==1)a.x=hi.x;if(side==2)a.y=lo.y;
  if(side==3)a.y=hi.y;if(side==4)a.z=lo.z;if(side==5)a.z=hi.z;
 }return a;
}
float3 collide(float3 a,float3 old){
 float r=d*.4;a.x=clamp(a.x,-2.67+r,2.67-r);a.y=clamp(a.y,-2.78+r,3.18-r);a.z=max(a.z,-.175+r);
 if(a.z<.32+r)a.y=min(a.y,1.59-r);
 a=box(a,old,float3(-1.20,.62,3.79),float3(1.20,3.03,4.155));
 a=box(a,old,float3(-1.325,.62,4.0),float3(-1.075,3.05,4.68));
 a=box(a,old,float3(1.075,.62,4.0),float3(1.325,3.05,4.68));
 return box(a,old,float3(-1.325,2.99,4),float3(1.325,3.16,4.68));
}

[numthreads(128,1,1)] void ClearSpawn(uint id:SV_DispatchThreadID){if(id<N)Out[id]=0;}
[numthreads(128,1,1)] void Collect(uint id:SV_DispatchThreadID){
 if(id>=N)return;float3 a=P[id].xyz;
 if(a.z<.22&&a.y< -1.65){uint slot;InterlockedAdd(Stats[8],1,slot);OutCells[slot]=id;}
}
[numthreads(128,1,1)] void Inject(uint slot:SV_DispatchThreadID){
 if(slot>=nozzleWidth*nozzleLayers||slot>=Stats[8])return;
 uint layer=slot/nozzleWidth,x=slot%nozzleWidth;
 float3 nozzle=float3(-1.015+d*.5+x*d,2.91,4.155+d*.5+layer*d);
 int3 c=grid(nozzle);bool occupied=false;
 [loop]for(int z=-1;z<=1;z++)[loop]for(int y=-1;y<=1;y++)[loop]for(int xx=-1;xx<=1;xx++){
  [loop]for(int index=Head[address(c+int3(xx,y,z))];index<Head[address(c+int3(xx,y,z))+1];index++){int j=Next[index];
   float3 r=P[j].xyz-nozzle;if(dot(r,r)<d*d*.85)occupied=true;
  }
 }
 if(!occupied){uint target=Cells[slot];Out[target]=float4(nozzle,1);InterlockedAdd(Stats[5],1);}
}
[numthreads(128,1,1)] void Predict(uint id:SV_DispatchThreadID){
 if(id>=N)return;float4 spawn=Spawn[id];float3 a=spawn.w>0?spawn.xyz:P[id].xyz;
 float3 v=spawn.w>0?float3(0,-1.05,0):V[id].xyz;v.z-=gravity*dt;
 Out[id]=float4(collide(a+v*dt,a),P[id].w);
 OutV[id]=float4(a,0);
}
[numthreads(128,1,1)] void CountGrid(uint id:SV_DispatchThreadID){
 if(id<N)InterlockedAdd(OutHead[address(grid(P[id].xyz))],1);
}
groupshared uint scanvalues[256];
[numthreads(256,1,1)] void ScanGroups(uint id:SV_DispatchThreadID,uint local:SV_GroupIndex,uint3 group:SV_GroupID){
 uint value=id<pad0?uint(Head[id]):0;scanvalues[local]=value;GroupMemoryBarrierWithGroupSync();
 [unroll]for(uint offset=1;offset<256;offset*=2){
  uint add=local>=offset?scanvalues[local-offset]:0;GroupMemoryBarrierWithGroupSync();
  scanvalues[local]+=add;GroupMemoryBarrierWithGroupSync();
 }
 if(id<pad0)OutHead[id]=scanvalues[local]-value;
 if(local==255)OutCells[group.x]=scanvalues[local];
}
[numthreads(128,1,1)] void AddOffsets(uint id:SV_DispatchThreadID){if(id<pad0)OutHead[id]+=Cells[id/256];}
[numthreads(1,1,1)] void SetGridEnd(uint id:SV_DispatchThreadID){OutHead[pad0]=N;}
[numthreads(128,1,1)] void ScatterIndices(uint id:SV_DispatchThreadID){
 if(id>=N)return;int cell=address(grid(P[id].xyz)),slot;
 InterlockedAdd(OutNext[cell],1,slot);OutCells[Head[cell]+slot]=id;
}
[numthreads(128,1,1)] void GatherSorted(uint id:SV_DispatchThreadID){
 if(id>=N)return;int j=Next[id];Out[id]=P[j];OutV[id]=V[j];
}
[numthreads(128,1,1)] void IdentityIndices(uint id:SV_DispatchThreadID){if(id<N)OutNext[id]=id;}
[numthreads(128,1,1)] void Lambda(uint id:SV_DispatchThreadID){
 if(id>=N)return;float3 a=P[id].xyz;float mi=P[id].w;int3 c=grid(a);float rho=mi*weight(0),g2=0;float3 gi=0;
 [loop]for(int z=-1;z<=1;z++)[loop]for(int y=-1;y<=1;y++)[loop]for(int x=-1;x<=1;x++){
  [loop]for(int index=Head[address(c+int3(x,y,z))];index<Head[address(c+int3(x,y,z))+1];index++)if(Next[index]!=int(id)){int j=Next[index];
   float3 r=a-P[j].xyz;float mj=P[j].w;rho+=mj*weight(dot(r,r));float3 g=mj*grad(r);gi+=g;g2+=dot(g,g)/mj;
  }
 }
 float C=max(rho-1,-.025*cohesion);float lambda=-C/(g2+dot(gi,gi)/mi+.02/(h*h));
 Out[id]=float4(lambda,rho,0,0);
}
[numthreads(128,1,1)] void Correct(uint id:SV_DispatchThreadID){
 if(id>=N)return;float3 a=P[id].xyz;int3 c=grid(a);float3 dp=0;float wq=weight(.09*h*h);
 [loop]for(int z=-1;z<=1;z++)[loop]for(int y=-1;y<=1;y++)[loop]for(int x=-1;x<=1;x++){
  [loop]for(int index=Head[address(c+int3(x,y,z))];index<Head[address(c+int3(x,y,z))+1];index++)if(Next[index]!=int(id)){int j=Next[index];
   float3 r=a-P[j].xyz;float w=weight(dot(r,r))/wq;float corr=-.00015*d*d*w*w*w*w;
   dp+=grad(r)*(Aux[id].x*P[j].w/P[id].w+Aux[j].x+corr*P[j].w);
  }
 }
 float len=length(dp);if(len>d*.25)dp*=d*.25/len;
 float3 old=V[id].xyz;
 Out[id]=float4(collide(a+dp,old),P[id].w);
}
[numthreads(128,1,1)] void Velocity(uint id:SV_DispatchThreadID){
 if(id>=N)return;float3 old=V[id].xyz;
 Out[id]=float4((P[id].xyz-old)/dt,0);
}
[numthreads(128,1,1)] void Finish(uint id:SV_DispatchThreadID){
 if(id>=N)return;float3 a=P[id].xyz,dv=0;int3 c=grid(a);int close=0;
 [loop]for(int z=-1;z<=1;z++)[loop]for(int y=-1;y<=1;y++)[loop]for(int x=-1;x<=1;x++){
  [loop]for(int index=Head[address(c+int3(x,y,z))];index<Head[address(c+int3(x,y,z))+1];index++)if(Next[index]!=int(id)){int j=Next[index];
   float3 r=a-P[j].xyz;float r2=dot(r,r);float w=weight(r2);dv+=(V[j].xyz-V[id].xyz)*w*P[j].w;
   if(r2<h*h*.64)close++;
  }
 }
 Out[id]=float4(V[id].xyz+viscosity*dv,close<5?d*.43*pow(P[id].w,1./3.):0);
}
[numthreads(128,1,1)] void Diagnose(uint id:SV_DispatchThreadID){
 if(id>=N)return;float3 a=P[id].xyz;int3 c=grid(a);float rho=0;
 [loop]for(int z=-1;z<=1;z++)[loop]for(int y=-1;y<=1;y++)[loop]for(int x=-1;x<=1;x++)
  [loop]for(int index=Head[address(c+int3(x,y,z))];index<Head[address(c+int3(x,y,z))+1];index++){int j=Next[index];float3 r=a-P[j].xyz;rho+=P[j].w*weight(dot(r,r));}
 float compression=max(0,rho-1);InterlockedAdd(Stats[2],uint(min(100.,compression*compression)*1000000.));
 InterlockedMax(Stats[3],asuint(rho));
 if(a.z>.4&&a.z<3.9)InterlockedAdd(Stats[4],1);
 if(any(isnan(a))||any(isinf(a)))InterlockedAdd(Stats[6],1);
 InterlockedMax(Stats[7],asuint(length(V[id].xyz)));
}

int3 surfaceCell(uint id){return int3(id%sx,(id/sx)%sy,id/(sx*sy));}
int sa(int3 c){return(c.z*sy+c.y)*sx+c.x;}
float3 surfacePoint(int3 c){return surfOrigin.xyz+float3(c)*voxel;}
float fallBlend(float z){return smoothstep(.38,.62,z)*(1-smoothstep(3.90,4.13,z));}

// Weighted covariance PCA after Yu & Turk (2010/2013). Only reconstruction data is written.
void jacobi(inout float3x3 A,inout float3x3 R,int p,int q){
 float apq=A[p][q];if(abs(apq)<1e-10)return;
 float tau=(A[q][q]-A[p][p])/(2*apq);
 float t=(tau>=0?1.:-1.)/(abs(tau)+sqrt(1+tau*tau));float cs=rsqrt(1+t*t),sn=t*cs;
 float app=A[p][p],aqq=A[q][q];A[p][p]=app-t*apq;A[q][q]=aqq+t*apq;A[p][q]=A[q][p]=0;
 [unroll]for(int k=0;k<3;k++){
  if(k!=p&&k!=q){float kp=A[k][p],kq=A[k][q];A[k][p]=A[p][k]=cs*kp-sn*kq;A[k][q]=A[q][k]=sn*kp+cs*kq;}
  float rp=R[k][p],rq=R[k][q];R[k][p]=cs*rp-sn*rq;R[k][q]=sn*rp+cs*rq;
 }
}
[numthreads(128,1,1)] void Anisotropy(uint id:SV_DispatchThreadID){
 if(id>=N)return;float3 a=P[id].xyz;uint base=id*4;
 Out[base]=float4(a,0);Out[base+1]=float4(1,0,0,1);Out[base+2]=float4(0,1,0,1);Out[base+3]=float4(0,0,1,0);
 OutV[base]=0;OutV[base+1]=0;OutV[base+2]=0;OutV[base+3]=0;
 float band=fallBlend(a.z),strength=aniso.x*band;
 if(strength<=.00001&&(film.x==0||band<=.00001))return;
 float radius=2*h,sum=0;float3 mean=0;float3x3 moment=0;uint count=0;int3 c=grid(a);
 int3 lo=max(c-2,0),hi=min(c+2,int3(nx,ny,nz)-1);
 [loop]for(int z=lo.z;z<=hi.z;z++)[loop]for(int y=lo.y;y<=hi.y;y++)[loop]for(int x=lo.x;x<=hi.x;x++){
  int cell=address(int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   int j=Next[at];float3 r=P[j].xyz-a;float len=length(r);if(len>=radius)continue;
   float u=len/radius,w=P[j].w*(1-u*u*u);sum+=w;mean+=w*r;count++;
   moment[0]+=w*r.x*r;moment[1]+=w*r.y*r;moment[2]+=w*r.z*r;
  }
 }
 if(count<uint(min(aniso.z,film.x>0?film.z:aniso.z))||sum<=1e-6)return;
 mean/=sum;float3x3 C=moment/sum;
 C[0]-=mean.x*mean;C[1]-=mean.y*mean;C[2]-=mean.z*mean;
 float3x3 R=float3x3(1,0,0,0,1,0,0,0,1);
 [unroll]for(int sweep=0;sweep<5;sweep++){jacobi(C,R,0,1);jacobi(C,R,0,2);jacobi(C,R,1,2);}
 float3 eig=max(float3(C[0][0],C[1][1],C[2][2]),1e-9);
 float biggest=max(eig.x,max(eig.y,eig.z));
 int small=eig.x<eig.y?0:1;if(eig.z<eig[small])small=2;
 float middle=eig.x+eig.y+eig.z-biggest-eig[small];
 if(film.x>0&&count>=uint(film.z)&&eig[small]<.2*biggest&&middle>.15*biggest&&eig[small]<.000324){
  int ia=(small+1)%3,ib=(small+2)%3;
  float3 normal=float3(R[0][small],R[1][small],R[2][small]);
  float3 ta=float3(R[0][ia],R[1][ia],R[2][ia]),tb=float3(R[0][ib],R[1][ib],R[2][ib]);
  float ra=clamp(2*sqrt(eig[ia]),.7*d,h),rb=clamp(2*sqrt(eig[ib]),.7*d,h);
  float halfThickness=max(.5*film.y,min(.025,1.5*sqrt(eig[small])));
  float3 centerShift=mean*.5;float shiftLength=length(centerShift);if(shiftLength>.35*d)centerShift*=.35*d/shiftLength;
  OutV[base]=float4(a+centerShift,1);OutV[base+1]=float4(normal,halfThickness);
  OutV[base+2]=float4(ta,ra);OutV[base+3]=float4(tb,rb);
  int3 flo=max(c-2,0),fhi=min(c+2,int3(nx,ny,nz)-1);
  [loop]for(int fz=flo.z;fz<=fhi.z;fz++)[loop]for(int fy=flo.y;fy<=fhi.y;fy++)[loop]for(int fx=flo.x;fx<=fhi.x;fx++)
   InterlockedOr(OutHead[address(int3(fx,fy,fz))],1);
 }
 if(count<uint(aniso.z)||strength<=.00001)return;
 eig=max(eig,biggest/clamp(aniso.y,1.,4.));
 // Volume-preserving adaptation: dimensionless axes replace the paper's scene-dependent k_s.
 float geometric=pow(eig.x*eig.y*eig.z,1./3.);float3 axes=pow(eig/geometric,strength);
 float3 inv=1/axes;float3x3 G=0;
 [unroll]for(int row=0;row<3;row++)[unroll]for(int col=0;col<3;col++)
  G[row][col]=R[row][0]*inv.x*R[col][0]+R[row][1]*inv.y*R[col][1]+R[row][2]*inv.z*R[col][2];
 float3 shift=mean*(aniso.w*strength);float shiftlen=length(shift);if(shiftlen>d*.35)shift*=d*.35/shiftlen;
 Out[base]=float4(a+shift,1);Out[base+1]=float4(G[0],inv.x*inv.y*inv.z);
 Out[base+2]=float4(G[1],max(axes.x,max(axes.y,axes.z)));
 Out[base+3]=float4(G[2],float(count));
 // Conservative mask for the maximum 2.52*h semiaxis plus the limited center displacement.
 lo=max(c-3,0);hi=min(c+3,int3(nx,ny,nz)-1);
 [loop]for(int zz=lo.z;zz<=hi.z;zz++)[loop]for(int yy=lo.y;yy<=hi.y;yy++)[loop]for(int xx=lo.x;xx<=hi.x;xx++)
  InterlockedOr(OutNext[address(int3(xx,yy,zz))],1);
}
[numthreads(128,1,1)] void DensityField(uint id:SV_DispatchThreadID){
 if(id>=sx*sy*sz)return;float3 a=surfacePoint(surfaceCell(id));int3 c=grid(a);float density=0;
 [loop]for(int z=-1;z<=1;z++)[loop]for(int y=-1;y<=1;y++)[loop]for(int x=-1;x<=1;x++)
  [loop]for(int index=Head[address(c+int3(x,y,z))];index<Head[address(c+int3(x,y,z))+1];index++){int j=Next[index];float3 r=a-P[j].xyz;density+=P[j].w*weight(dot(r,r));}
 OutField[id]=density;
}
[numthreads(128,1,1)] void AnisotropicField(uint id:SV_DispatchThreadID){
 if(id>=sx*sy*sz)return;float3 a=surfacePoint(surfaceCell(id));float density=Field[id];int3 c=grid(a);
 // Keep both pools' scalar field exactly on its original reconstruction path.
 if(a.z<=.30||a.z>=4.14||ShapeMask[address(c)]==0){OutField[id]=density;return;}
 int3 lo=max(c-3,0),hi=min(c+3,int3(nx,ny,nz)-1);
 [loop]for(int z=lo.z;z<=hi.z;z++)[loop]for(int y=lo.y;y<=hi.y;y++)[loop]for(int x=lo.x;x<=hi.x;x++){
  int cell=address(int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   int j=Next[at];uint b=j*4;float4 center=Shape[b];if(center.w==0)continue;
   float3 r=a-center.xyz;float4 g0=Shape[b+1];float3 warped=float3(dot(g0.xyz,r),dot(Shape[b+2].xyz,r),dot(Shape[b+3].xyz,r));
   float3 original=a-P[j].xyz;density+=P[j].w*(g0.w*weight(dot(warped,warped))-weight(dot(original,original)));
  }
 }
 OutField[id]=max(0,density);
}

// Rendering fallback for coherently advected, dilute sheets whose particle cloud
// has spread in the normal direction. A larger PCA neighborhood can identify
// sheet structure without requiring the samples to lie within 18 mm of a plane.
// This changes reconstruction support, not particle positions or fluid volume.
[numthreads(128,1,1)] void StretchFilm(uint id:SV_DispatchThreadID){
 if(id>=N)return;uint base=id*4;
 [unroll]for(uint k=0;k<4;k++)Out[base+k]=FilmShape[base+k];
 float3 a=P[id].xyz,vi=V[id].xyz;
 if(FilmShape[base].w>0||a.z<=.40||a.z>=4.08||vi.z>=-.75)return;
 float speed=length(vi);if(speed<1e-5)return;float3 direction=vi/speed;
 float radius=3*h,sum=0,coherent=0,rho=0;uint count=0;float3 mean=0;float3x3 C=0;
 int3 c=grid(a),lo=max(c-3,0),hi=min(c+3,int3(nx,ny,nz)-1);
 [loop]for(int z=lo.z;z<=hi.z;z++)[loop]for(int y=lo.y;y<=hi.y;y++)[loop]for(int x=lo.x;x<=hi.x;x++){
  int cell=address(int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   int j=Next[at];if(P[j].z<=.30||P[j].z>=4.14)continue;
   float3 r=P[j].xyz-a;float len=length(r);if(len>=radius)continue;
   float t=len/radius,w=P[j].w*(1-t*t*t);sum+=w;mean+=w*r;count++;
   C[0]+=w*r.x*r;C[1]+=w*r.y*r;C[2]+=w*r.z*r;
   rho+=P[j].w*weight(dot(r,r));
   float sj=length(V[j].xyz);if(sj>1e-5&&dot(direction,V[j].xyz/sj)>.96)coherent+=w;
  }
 }
 if(count<20||sum<1e-6||coherent<.96*sum||rho>.5)return;
 mean/=sum;C/=sum;C[0]-=mean.x*mean;C[1]-=mean.y*mean;C[2]-=mean.z*mean;
 float3x3 R=float3x3(1,0,0,0,1,0,0,0,1);
 [unroll]for(int sweep=0;sweep<5;sweep++){jacobi(C,R,0,1);jacobi(C,R,0,2);jacobi(C,R,1,2);}
 float3 eig=max(float3(C[0][0],C[1][1],C[2][2]),1e-9);
 int small=eig.x<eig.y?0:1;if(eig.z<eig[small])small=2;
 float big=max(eig.x,max(eig.y,eig.z)),mid=eig.x+eig.y+eig.z-big-eig[small];
 if(eig[small]>.22*big||mid<.25*big||eig[small]>.0036)return;
 int ia=(small+1)%3,ib=(small+2)%3;
 float3 normal=float3(R[0][small],R[1][small],R[2][small]);
 float3 ta=float3(R[0][ia],R[1][ia],R[2][ia]),tb=float3(R[0][ib],R[1][ib],R[2][ib]);
 float3 shift=.5*mean;float len=length(shift);if(len>.35*d)shift*=.35*d/len;
 // Zero means inferred display thickness, not coincident front/back geometry.
 float halfThickness=film.y>0?.5*film.y:min(.025,1.5*sqrt(eig[small]));
 Out[base]=float4(a+shift,1);Out[base+1]=float4(normal,halfThickness);
 Out[base+2]=float4(ta,clamp(2*sqrt(eig[ia]),.7*d,h));
 Out[base+3]=float4(tb,clamp(2*sqrt(eig[ib]),.7*d,h));
 lo=max(c-2,0);hi=min(c+2,int3(nx,ny,nz)-1);
 [loop]for(int zz=lo.z;zz<=hi.z;zz++)[loop]for(int yy=lo.y;yy<=hi.y;yy++)[loop]for(int xx=lo.x;xx<=hi.x;xx++)
  InterlockedOr(OutHead[address(int3(xx,yy,zz))],1);
}

// Rendering-only thin sheets: geometric ellipsoid union after Ando et al. section 5.3.
// Dilate the normal radius for reliable raster capture, then reproject the extracted mesh.
float filmDistance2(uint b,float3 q){
 float3 r=q-FilmShape[b].xyz;float4 n=FilmShape[b+1],a=FilmShape[b+2],v=FilmShape[b+3];
 float halfRaster=max(n.w,.75*voxel);
 float3 t=float3(dot(r,a.xyz)/a.w,dot(r,v.xyz)/v.w,dot(r,n.xyz)/halfRaster);
 return dot(t,t);
}
[numthreads(128,1,1)] void ThinFilmField(uint id:SV_DispatchThreadID){
 if(id>=sx*sy*sz)return;float3 q=surfacePoint(surfaceCell(id));float density=Field[id];int3 c=grid(q);
 if(q.z<=.30||q.z>=4.14||FilmMask[address(c)]==0){OutField[id]=density;return;}
 float best=2;int3 lo=max(c-2,0),hi=min(c+2,int3(nx,ny,nz)-1);
 [loop]for(int z=lo.z;z<=hi.z;z++)[loop]for(int y=lo.y;y<=hi.y;y++)[loop]for(int x=lo.x;x<=hi.x;x++){
  int cell=address(int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   uint b=Next[at]*4;if(FilmShape[b].w>0)best=min(best,filmDistance2(b,q));
  }
 }
 if(best<2)density=max(density,.42+(1-best)*.42);
 OutField[id]=density;
}
[numthreads(128,1,1)] void ProjectThinFilm(uint id:SV_DispatchThreadID){
 if(id>=min(Stats[0],maxVertices))return;float4 vertex=P[id];float3 q=vertex.xyz;int3 c=grid(q);
 if(q.z<=.30||q.z>=4.14||FilmMask[address(c)]==0){Out[id]=vertex;return;}
 float best=1.6;int chosen=-1;int3 lo=max(c-2,0),hi=min(c+2,int3(nx,ny,nz)-1);
 [loop]for(int z=lo.z;z<=hi.z;z++)[loop]for(int y=lo.y;y<=hi.y;y++)[loop]for(int x=lo.x;x<=hi.x;x++){
  int cell=address(int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   uint b=Next[at]*4;if(FilmShape[b].w==0)continue;float value=filmDistance2(b,q);
   if(value<best){best=value;chosen=int(b);}
  }
 }
 if(chosen>=0){
  float4 normal=FilmShape[chosen+1];float halfRaster=max(normal.w,.75*voxel);
  float distance=dot(q-FilmShape[chosen].xyz,normal.xyz);
  q+=normal.xyz*distance*(normal.w/halfRaster-1)*fallBlend(q.z);
 }
 Out[id]=float4(q,vertex.w);
}

[numthreads(128,1,1)] void DropletVisibility(uint id:SV_DispatchThreadID){
 if(id>=N)return;float radius=V[id].w;
 if(radius>0&&(Shape[id*4].w>0||(film.x>0&&FilmShape[id*4].w>0))){
  float3 q=(P[id].xyz-surfOrigin.xyz)/voxel;int3 c=int3(floor(q));float3 t=q-c;float value=0;
  if(all(c>=0)&&all(c<int3(sx,sy,sz)-1)){
   [unroll]for(int z=0;z<2;z++)[unroll]for(int y=0;y<2;y++)[unroll]for(int x=0;x<2;x++)
    value+=Field[sa(c+int3(x,y,z))]*(x?t.x:1-t.x)*(y?t.y:1-t.y)*(z?t.z:1-t.z);
   if(value>=.42)radius=0;
  }
 }
 OutField[id]=radius;
}
static const int3 corners[8]={int3(0,0,0),int3(1,0,0),int3(1,1,0),int3(0,1,0),int3(0,0,1),int3(1,0,1),int3(1,1,1),int3(0,1,1)};
static const int2 edges[12]={int2(0,1),int2(1,2),int2(2,3),int2(3,0),int2(4,5),int2(5,6),int2(6,7),int2(7,4),int2(0,4),int2(1,5),int2(2,6),int2(3,7)};
[numthreads(128,1,1)] void SurfaceVertices(uint id:SV_DispatchThreadID){
 if(id>=sx*sy*sz)return;OutCells[id]=-1;int3 c=surfaceCell(id);
 if(any(c>=int3(sx,sy,sz)-1))return;
 float f[8];bool low=false,high=false;
 [unroll]for(int k=0;k<8;k++){f[k]=Field[sa(c+corners[k])];low=low||(f[k]<.42);high=high||(f[k]>=.42);}
 if(!low||!high)return;float3 avg=0;int n=0;
 [unroll]for(int e=0;e<12;e++){int a=edges[e].x,b=edges[e].y;
  if((f[a]<.42)!=(f[b]<.42)){float t=(.42-f[a])/(f[b]-f[a]);avg+=lerp(float3(corners[a]),float3(corners[b]),t);n++;}}
 uint index;InterlockedAdd(Stats[0],1,index);
 if(index>=maxVertices){InterlockedAdd(Stats[9],1);return;}
 OutCells[id]=index;Out[index]=float4(surfacePoint(c)+avg*(voxel/n),float(id));
}
void quad(int a,int b,int c,int e,bool positive){
 if(min(min(a,b),min(c,e))<0)return;
 if(!positive){int tmp=b;b=e;e=tmp;}
 uint first;InterlockedAdd(Stats[1],1,first);if(first>=maxFaces){InterlockedAdd(Stats[9],1);return;}
 OutFaces[first]=uint4(a,b,c,e);
}
[numthreads(128,1,1)] void SurfaceFaces(uint id:SV_DispatchThreadID){
 if(id>=sx*sy*sz)return;int3 c=surfaceCell(id);if(any(c<1)||any(c>=int3(sx,sy,sz)-1))return;
 bool inside=Field[id]>=.42;
 if(inside!=(Field[id+1]>=.42))quad(Cells[id],Cells[id-sx],Cells[id-sx-sx*sy],Cells[id-sx*sy],inside);
 if(inside!=(Field[id+sx]>=.42))quad(Cells[id],Cells[id-sx*sy],Cells[id-1-sx*sy],Cells[id-1],inside);
 if(inside!=(Field[id+sx*sy]>=.42))quad(Cells[id],Cells[id-1],Cells[id-1-sx],Cells[id-sx],inside);
}
[numthreads(128,1,1)] void SmoothSurface(uint id:SV_DispatchThreadID){
 if(id>=min(Stats[0],maxVertices))return;float4 a=P[id];int root=int(a.w);int3 c=surfaceCell(root);float3 avg=0;int n=0;
 int offsets[6]={-1,1,-int(sx),int(sx),-int(sx*sy),int(sx*sy)};
 [unroll]for(int k=0;k<6;k++){int b=Cells[root+offsets[k]];if(b>=0){avg+=P[b].xyz;n++;}}
 Out[id]=float4(n?lerp(a.xyz,avg/n,cohesion):a.xyz,a.w);
}

// Sheet preservation inspired by Ando, Thuerey and Tsuruno (2012).
// This PBF adaptation uses fixed support h and variable mass. No FLIP grid.
bool rim(float3 a){return a.y>.38&&a.y<.85&&a.z>4.17&&a.z<4.53&&abs(a.x)<1.025;}
bool sheetRegion(float3 a){return (a.z>=.48&&a.z<=4.12)||(flow.x>0&&rim(a));}
uint reserveParticles(uint count){
 uint expected=Stats[10],previous;
 [allow_uav_condition][loop]while(expected+count<=uint(sheet.y)){
  InterlockedCompareExchange(Stats[10],expected,expected+count,previous);
  if(previous==expected)return expected;expected=previous;
 }
 return 0xffffffff;
}
[numthreads(128,1,1)] void EdgeRefine(uint id:SV_DispatchThreadID){
 if(id>=N||P[id].w<=.55||!rim(P[id].xyz)||V[id].y>=-.15)return;
 float3 a=P[id].xyz,along=float3(0,V[id].y,V[id].z);along=normalize(along);
 float3 dx=float3(.25*d,0,0),ds=along*(.25*d);
 float3 q[4]={a-dx-ds,a+dx-ds,a-dx+ds,a+dx+ds};
 [unroll]for(int k=0;k<4;k++)if(length(collide(q[k],a)-q[k])>1e-6)return;
 uint slot=reserveParticles(3);if(slot==0xffffffff)return;
 float4 velocity=V[id];velocity.w*=pow(.25,1./3.);
 Out[id]=float4(q[0],P[id].w*.25);OutV[id]=velocity;
 [unroll]for(int j=0;j<3;j++){Out[slot+j]=float4(q[j+1],P[id].w*.25);OutV[slot+j]=velocity;}
 InterlockedAdd(Stats[12],3);InterlockedAdd(Stats[0],1);
}
[numthreads(128,1,1)] void SheetDetect(uint id:SV_DispatchThreadID){
 if(id>=N)return;Out[id]=0;uint base=id*4;
 OutV[base]=0;OutV[base+1]=float4(1,0,0,0);OutV[base+2]=float4(0,1,0,0);OutV[base+3]=float4(0,0,1,0);
 float3 a=P[id].xyz;if(!sheetRegion(a))return;
 float sum=0,rho=0;float3 mean=0;float3x3 C=0;int count=0;int3 c=grid(a);
 [loop]for(int z=-2;z<=2;z++)[loop]for(int y=-2;y<=2;y++)[loop]for(int x=-2;x<=2;x++){
  int cell=address(c+int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   int j=Next[at];float3 r=P[j].xyz-a;float len=length(r);if(len>=2*h)continue;
   float t=len/(2*h),w=P[j].w*(1-t*t*t);sum+=w;mean+=w*r;count++;
   C[0]+=w*r.x*r;C[1]+=w*r.y*r;C[2]+=w*r.z*r;rho+=P[j].w*weight(dot(r,r));
  }
 }
 if(count<8||sum<1e-6||rho>.8)return;
 mean/=sum;C/=sum;C[0]-=mean.x*mean;C[1]-=mean.y*mean;C[2]-=mean.z*mean;
 float3x3 R=float3x3(1,0,0,0,1,0,0,0,1);
 [unroll]for(int sweep=0;sweep<5;sweep++){jacobi(C,R,0,1);jacobi(C,R,0,2);jacobi(C,R,1,2);}
 float3 eig=max(float3(C[0][0],C[1][1],C[2][2]),0);
 int small=eig.x<eig.y?0:1;if(eig.z<eig[small])small=2;
 float big=max(eig.x,max(eig.y,eig.z)),mid=eig.x+eig.y+eig.z-big-eig[small];
 if(big<1e-8||eig[small]>.2*big||mid<.15*big)return;
 float3 normal=float3(R[0][small],R[1][small],R[2][small]);
 Out[id]=float4(normal,1);OutV[base]=float4(normal,1);InterlockedAdd(Stats[14],1);
 // Dimensionless inverse covariance, with no axis expanded beyond the original support.
 float3 inv=big/max(eig,big/8.);float3x3 G=0;
 [unroll]for(int row=0;row<3;row++)[unroll]for(int col=0;col<3;col++)
  G[row][col]=R[row][0]*inv.x*R[col][0]+R[row][1]*inv.y*R[col][1]+R[row][2]*inv.z*R[col][2];
 OutV[base+1]=float4(G[0],0);OutV[base+2]=float4(G[1],0);OutV[base+3]=float4(G[2],0);
}
float localSpacing(int i,int j){return .5*d*(pow(P[i].w,1./3.)+pow(P[j].w,1./3.));}
float3 candidate(int i,int j){return (P[i].xyz*P[i].w+P[j].xyz*P[j].w)/(P[i].w+P[j].w);}
[numthreads(128,1,1)] void SheetPairs(uint id:SV_DispatchThreadID){
 if(id>=N)return;OutNext[id]=-1;if(Shape[id].w==0||P[id].w<sheet.z)return;
 float3 a=P[id].xyz;int3 c=grid(a);float best=100;int partner=-1;
 [loop]for(int z=-2;z<=2;z++)[loop]for(int y=-2;y<=2;y++)[loop]for(int x=-2;x<=2;x++){
  int cell=address(c+int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   int j=Next[at];if(j<=int(id)||Shape[j].w==0||P[j].w<sheet.z)continue;
   float3 r=P[j].xyz-a;float r2=dot(r,r);
   float spacing=localSpacing(id,j),minimum=flow.x>0&&rim(a)?1.4:1.7;
   if(r2<minimum*minimum*spacing*spacing||r2>12.25*spacing*spacing||r2>=best)continue;
   if(dot(r,V[j].xyz-V[id].xyz)<=.00001)continue;
   if(abs(dot(Shape[id].xyz,Shape[j].xyz))<.75)continue;
   if(abs(dot(normalize(r),Shape[id].xyz))>.35||abs(dot(normalize(r),Shape[j].xyz))>.35)continue;
   float3 q=candidate(id,j);int3 qc=grid(q);bool empty=true;
   [loop]for(int zz=-1;zz<=1;zz++)[loop]for(int yy=-1;yy<=1;yy++)[loop]for(int xx=-1;xx<=1;xx++){
    int qcell=address(qc+int3(xx,yy,zz));
    [loop]for(int k=Head[qcell];k<Head[qcell+1];k++){float3 delta=P[Next[k]].xyz-q;if(dot(delta,delta)<.64*spacing*spacing)empty=false;}
   }
   if(empty){best=r2;partner=j;}
  }
 }
 OutNext[id]=partner;if(partner>=0)InterlockedAdd(Stats[15],1);
}
[numthreads(128,1,1)] void SheetSplit(uint id:SV_DispatchThreadID){
 if(id>=N)return;int j=Cells[id];if(j<0)return;float3 q=candidate(id,j);int3 c=grid(q);
 // Suppress overlapping candidates using immutable indices before claiming parents.
 [loop]for(int z=-2;z<=2;z++)[loop]for(int y=-2;y<=2;y++)[loop]for(int x=-2;x<=2;x++){
  int cell=address(c+int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   int k=Next[at];if(k>=int(id))continue;int l=Cells[k];if(l<0)continue;
   float3 delta=candidate(k,l)-q;float spacing=.5*(localSpacing(id,j)+localSpacing(k,l));
   if(dot(delta,delta)<.64*spacing*spacing)return;
  }
 }
 int previous;InterlockedCompareExchange(OutNext[id],0,1,previous);if(previous!=0)return;
 InterlockedCompareExchange(OutNext[j],0,1,previous);if(previous!=0)return;
 uint slot=reserveParticles(1);if(slot==0xffffffff)return;
 float mi=P[id].w,mj=P[j].w;float mass=(mi+mj)/3;
 Out[id]=float4(P[id].xyz,mi*(2./3.));Out[j]=float4(P[j].xyz,mj*(2./3.));
 Out[slot]=float4(q,mass);OutV[slot]=float4((mi*V[id].xyz+mj*V[j].xyz)/(mi+mj),0);
 InterlockedAdd(Stats[12],1);
}
[numthreads(128,1,1)] void MergePairs(uint id:SV_DispatchThreadID){
 if(id>=N)return;OutNext[id]=-1;float4 a=P[id];if(a.z>.10||a.w<=0)return;
 int3 c=grid(a.xyz);float best=1.21*d*d;int partner=-1;
 [loop]for(int z=-1;z<=1;z++)[loop]for(int y=-1;y<=1;y++)[loop]for(int x=-1;x<=1;x++){
  int cell=address(c+int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   int j=Next[at];float4 b=P[j];if(j==int(id)||b.z>.1||b.w<=0||(a.w>=.99||b.w>=.99)||a.w+b.w>1.05)continue;
   float3 r=b.xyz-a.xyz;float r2=dot(r,r);if(r2<best){best=r2;partner=j;}
  }
 }
 OutNext[id]=partner;
}
[numthreads(128,1,1)] void SheetMerge(uint id:SV_DispatchThreadID){
 if(id>=N)return;int j=Cells[id];if(j<=int(id)||Cells[j]!=int(id))return;
 float mi=P[id].w,mj=P[j].w;
 Out[id]=float4(candidate(id,j),mi+mj);Out[j]=0;
 OutV[id]=float4((mi*V[id].xyz+mj*V[j].xyz)/(mi+mj),0);InterlockedAdd(Stats[13],1);
}
[numthreads(128,1,1)] void AliveFlags(uint id:SV_DispatchThreadID){if(id<N)OutHead[id]=P[id].w>0?1:0;}
[numthreads(128,1,1)] void Compact(uint id:SV_DispatchThreadID){
 if(id>=N||P[id].w<=0)return;int slot=Head[id];Out[slot]=P[id];OutV[slot]=V[id];InterlockedAdd(Stats[11],1);
}

// Symmetric anisotropic redistribution inspired by equations 19-22 of Ando et al.
// PBF adaptation: mass-balanced pair shifts, tangent projection and a global cap.
float3 warp(uint base,float3 r){return float3(dot(Shape[base+1].xyz,r),dot(Shape[base+2].xyz,r),dot(Shape[base+3].xyz,r));}
[numthreads(128,1,1)] void SheetDisplacement(uint id:SV_DispatchThreadID){
 if(id>=N)return;Out[id]=0;uint b=id*4;if(Shape[b].w==0)return;
 float3 a=P[id].xyz,dp=0;float mi=P[id].w;int3 c=grid(a);
 [loop]for(int z=-1;z<=1;z++)[loop]for(int y=-1;y<=1;y++)[loop]for(int x=-1;x<=1;x++){
  int cell=address(c+int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   int j=Next[at];uint bj=j*4;if(j==int(id)||Shape[bj].w==0)continue;
   float3 r=P[j].xyz-a;float spacing=localSpacing(id,j),support=1.5*spacing;
   float3 wr=.5*(warp(b,r)+warp(bj,r));float len=length(wr);if(len<1e-7||len>=support)continue;
   float3 ni=Shape[b].xyz,nj=Shape[bj].xyz;if(abs(dot(ni,nj))<.75)continue;
   float3 normal=normalize(ni+(dot(ni,nj)<0?-nj:nj));
   float3 direction=wr/len;direction-=normal*dot(direction,normal);
   float w=max(0,1-len*len/(support*support));
   dp-=direction*(P[j].w/(mi+P[j].w))*w*spacing*(5*flow.y*flow.z);
  }
 }
 Out[id]=float4(dp,0);InterlockedMax(Stats[9],asuint(length(dp)));
}
[numthreads(128,1,1)] void ApplySheetShift(uint id:SV_DispatchThreadID){
 if(id>=N)return;float3 dp=Aux[id].xyz;float maximum=asfloat(Stats[9]);
 if(maximum>flow.w*d)dp*=flow.w*d/maximum;
 float3 q=P[id].xyz+dp;
 if(length(collide(q,P[id].xyz)-q)>1e-6)q=P[id].xyz;
 Out[id]=float4(q,P[id].w);if(length(q-P[id].xyz)>1e-8)InterlockedAdd(Stats[1],1);
}
[numthreads(128,1,1)] void ResampleShiftVelocity(uint id:SV_DispatchThreadID){
 if(id>=N)return;float3 q=Aux[id].xyz;
 if(length(q-P[id].xyz)<1e-8){OutV[id]=V[id];return;}
 float3 vel=0;float sum=0,best=1e9;float3 closest=V[id].xyz;int3 c=grid(q);
 [loop]for(int z=-1;z<=1;z++)[loop]for(int y=-1;y<=1;y++)[loop]for(int x=-1;x<=1;x++){
  int cell=address(c+int3(x,y,z));
  [loop]for(int at=Head[cell];at<Head[cell+1];at++){
   int j=Next[at];float3 r=P[j].xyz-q;float r2=dot(r,r);if(r2<best){best=r2;closest=V[j].xyz;}
   float radius=1.5*d*pow(P[j].w,1./3.);
   float w=P[j].w*max(0,radius*radius/max(r2,1e-12)-1);sum+=w;vel+=w*V[j].xyz;
  }
 }
 OutV[id]=float4(sum>1e-9?vel/sum:closest,V[id].w);
}
