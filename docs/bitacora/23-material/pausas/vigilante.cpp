#include <windows.h>
#include <cstdio>
#include <thread>
#include <atomic>
#pragma comment(lib,"winmm")
std::atomic<bool> stop{false};
void run(const char* n,int pr,FILE* f){ SetThreadPriority(GetCurrentThread(),pr); LARGE_INTEGER q,p,h; QueryPerformanceFrequency(&h); double ms=1000.0/h.QuadPart;
 QueryPerformanceCounter(&p); while(!stop){ Sleep(1); QueryPerformanceCounter(&q); double d=(q.QuadPart-p.QuadPart)*ms; if(d>12){fprintf(f,"%s %.3f %.1f\n",n,p.QuadPart*ms,d);fflush(f);} p=q; } }
int main(int c,char**v){ timeBeginPeriod(1); FILE*f=fopen(v[1],"w"); std::thread a(run,"normal",0,f),b(run,"critical",15,f); Sleep(atoi(v[2])*1000); stop=true;a.join();b.join(); }
