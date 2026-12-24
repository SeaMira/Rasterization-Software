// rnd2 <file> <threads> <bytes> <align> <flags: b=buffered r=buffered+random u=unbuffered> <seconds>
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <atomic>
#include <random>
#include <chrono>
#include <algorithm>
int main(int c,char**v){int T=atoi(v[2]);DWORD B=atoi(v[3]);size_t A=atoll(v[4]);char m=v[5][0];double S=atof(v[6]);
 DWORD fl=m=='u'?FILE_FLAG_NO_BUFFERING:m=='r'?FILE_FLAG_RANDOM_ACCESS:0;
 std::atomic<long long> n{0};std::vector<std::vector<float>> lat(T);auto t0=std::chrono::steady_clock::now();std::vector<std::thread> th;
 for(int t=0;t<T;t++)th.emplace_back([&,t]{std::mt19937_64 r(std::random_device{}()+t*7919ull);HANDLE f=CreateFileA(v[1],GENERIC_READ,FILE_SHARE_READ,0,OPEN_EXISTING,fl,0);LARGE_INTEGER N;GetFileSizeEx(f,&N);char*b=(char*)VirtualAlloc(0,B+4096,MEM_COMMIT,PAGE_READWRITE);
  for(;;){auto a=std::chrono::steady_clock::now();if(std::chrono::duration<double>(a-t0).count()>S)break;
   long long o=(long long)(r()%(N.QuadPart-B-A))/A*A;OVERLAPPED ov{};ov.Offset=(DWORD)o;ov.OffsetHigh=(DWORD)(o>>32);DWORD g;if(!ReadFile(f,b,B,&g,&ov)||g!=B){printf("err %lu\n",GetLastError());return;}n++;
   lat[t].push_back(std::chrono::duration<float,std::micro>(std::chrono::steady_clock::now()-a).count());}
  CloseHandle(f);});
 for(auto&t:th)t.join();std::vector<float>l;for(auto&x:lat)l.insert(l.end(),x.begin(),x.end());std::sort(l.begin(),l.end());
 printf("%c %2d threads %6lu B align %5zu: %8.0f reads/s %7.1f MB/s  latency us p50 %.0f p99 %.0f\n",m,T,B,A,n/S,n*(double)B/S/1e6,l[l.size()/2],l[l.size()*99/100]);}
