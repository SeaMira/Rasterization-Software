// gpuwho <out> <seconds>: GPU time of every process and engine, sampled as often as possible
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#pragma comment(lib,"pdh")
int main(int c,char**v){ FILE*f=fopen(v[1],"w"); PDH_HQUERY q; PDH_HCOUNTER h; PdhOpenQueryA(0,0,&q);
 auto r=PdhAddEnglishCounterA(q,"\\GPU Engine(*)\\Running Time",0,&h); if(r){fprintf(f,"error %lx\n",r);return 1;}
 LARGE_INTEGER a,p,o; QueryPerformanceFrequency(&p); double ms=1000.0/p.QuadPart; std::map<std::string,LONGLONG> last; double prev=0; std::vector<char> b; QueryPerformanceCounter(&o);
 for(;;){ PdhCollectQueryData(q); QueryPerformanceCounter(&a); double t=a.QuadPart*ms; if((a.QuadPart-o.QuadPart)*ms>atof(v[2])*1000)break;
  DWORD n=0,k=0; PdhGetRawCounterArrayA(h,&n,&k,0); b.resize(n+4096); n=(DWORD)b.size(); auto*it=(PDH_RAW_COUNTER_ITEM_A*)b.data(); if(PdhGetRawCounterArrayA(h,&n,&k,it)) continue;
  fprintf(f,"%.3f %.1f",t,t-prev); std::map<std::string,LONGLONG> sum; for(DWORD i=0;i<k;i++){ std::string s=it[i].szName; auto e=s.find("engtype_"); auto l=s.find("_luid"); sum[s.substr(4,l-4)+":"+s.substr(e+8)]+=it[i].RawValue.FirstValue; }
  for(auto&[s,x]:sum){ auto y=last.find(s); if(y!=last.end()&&x-y->second>5000){ std::string z=s; for(char&ch:z) if(ch==' ')ch='_'; fprintf(f," %s=%.1f",z.c_str(),(x-y->second)*1e-4);} } last=sum; prev=t; fprintf(f,"\n"); fflush(f); Sleep(5); }
 fclose(f); }
