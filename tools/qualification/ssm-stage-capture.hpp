// SPDX-License-Identifier: MIT
// Private fixture helper. Included after the common full-array fixture helpers.
// The owner allocates/retains the device span; this class owns only its files.
struct SsmStageCapture {
  static constexpr std::size_t guard=16;
  FILE *raw=nullptr,*meta=nullptr,*clock=nullptr;
  uint64_t *buffer=nullptr;
  std::size_t words=0;
  hipStream_t stream=nullptr;

  void open(const char *archive,uint64_t *storage,std::size_t count,hipStream_t s) {
    buffer=storage;words=count;stream=s;
    raw=std::fopen((std::string(archive)+".stages.bin").c_str(),"wx");
    require(raw!=nullptr,"Cannot create stage samples");
    meta=std::fopen((std::string(archive)+".stages.jsonl").c_str(),"wx");
    require(meta!=nullptr,"Cannot create stage metadata");
    int rate=0;check(hipDeviceGetAttribute(&rate,hipDeviceAttributeWallClockRate,0));
    require(rate>0,"Missing wall-clock rate");
    require(std::fprintf(meta,"{\"schema\":\"lie.ssm-stage-samples.v1\",\"wall_clock_khz\":%d,\"capacity_words\":%zu,\"guard_words\":16,\"marks_per_wave\":3,\"timer\":\"wall_clock64\",\"store_completion_sampled\":false}\n",rate,words)>0,
            "Cannot write timer identity");
    require(std::fflush(meta)==0,"Cannot flush timer identity");
    clock=std::fopen((std::string(archive)+".clock.jsonl").c_str(),"wx");
    require(clock!=nullptr,"Cannot create clock cross-check file");
  }
  void retain_clock(unsigned round,unsigned position,unsigned iterations,
                    double event_ms,uint64_t host_ns,const std::vector<uint64_t>&data) {
    require(data.size()==128,"Incomplete clock span");
    require(std::fprintf(clock,"{\"round\":%u,\"position\":%u,\"iterations\":%u,\"warmup\":%s,\"event_ms\":%.9g,\"host_ns\":%llu,\"values\":[",
      round,position,iterations,round<2?"true":"false",event_ms,
      static_cast<unsigned long long>(host_ns))>0,"Cannot write clock identity");
    for(std::size_t i=0;i<data.size();++i)
      require(std::fprintf(clock,"%s%llu",i?",":"",static_cast<unsigned long long>(data[i]))>0,
              "Cannot write clock span");
    require(std::fputs("]}\n",clock)>=0&&std::fflush(clock)==0,"Cannot flush clock span");
  }
  void reset() {
    check(hipMemsetAsync(buffer,0xff,(words+2*guard)*sizeof(uint64_t),stream));
  }
  bool launch(const void*w,const void*x,const float*c,const float*h,float*q,float*v,
      unsigned n,unsigned m,unsigned k,unsigned channels,unsigned taps,void*s) {
    return lie_qualify_ssm_stages(w,x,c,h,q,v,n,m,k,channels,taps,s,
                                  buffer+guard,words);
  }
  void retain(unsigned kind,unsigned index,unsigned rows) {
    // All samples and untouched guards/tails are retained before interpretation.
    const auto data=get(buffer,words+2*guard);
    const uint64_t header[4]={kind,index,rows,data.size()};
    require(std::fwrite(header,sizeof(header),1,raw)==1&&
            std::fwrite(data.data(),sizeof(uint64_t),data.size(),raw)==data.size()&&
            std::fflush(raw)==0,"Cannot retain complete stage samples");
    const std::size_t active=std::size_t((rows+127)/128)*64*8*3;
    require(active<=words,"Stage capture capacity exceeded");
    for(std::size_t i=0;i<guard;++i)require(data[i]==UINT64_MAX,"Stage prefix guard changed");
    for(std::size_t i=guard+active;i<data.size();++i)
      require(data[i]==UINT64_MAX,"Stage tail/guard changed");
    for(std::size_t i=guard;i<guard+active;i+=3)
      require(data[i]!=UINT64_MAX&&data[i]<data[i+1]&&data[i+1]<data[i+2]&&
              data[i+2]!=UINT64_MAX,"Missing or unordered wall-clock samples");
  }
  void require_blank() {
    for(auto value:get(buffer,words+2*guard))
      require(value==UINT64_MAX,"Rejected schedule wrote stage samples");
  }
  bool close() {
    bool ok=true;
    if(raw){ok=std::fclose(raw)==0;raw=nullptr;}
    if(meta){ok=(std::fclose(meta)==0)&&ok;meta=nullptr;}
    if(clock){ok=(std::fclose(clock)==0)&&ok;clock=nullptr;}
    return ok;
  }
};
