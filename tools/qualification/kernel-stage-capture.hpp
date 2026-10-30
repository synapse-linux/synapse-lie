// SPDX-License-Identifier: MIT
// Qualification-only file/span owner shared by SSM and HC diagnostics.
#ifndef LIE_QUALIFY_KERNEL_STAGE_CAPTURE_HPP
#define LIE_QUALIFY_KERNEL_STAGE_CAPTURE_HPP
template<class Protocol> struct KernelStageCapture {
  static constexpr std::size_t guard=16;
  FILE *raw=nullptr,*meta=nullptr,*clock=nullptr;
  uint64_t *buffer=nullptr;
  std::size_t words=0;
  hipStream_t stream=nullptr;

  KernelStageCapture()=default;
  KernelStageCapture(const KernelStageCapture&)=delete;
  KernelStageCapture& operator=(const KernelStageCapture&)=delete;
  ~KernelStageCapture(){(void)close();}
  void open(const char *archive,uint64_t *storage,std::size_t count,hipStream_t s) {
    require(!raw&&!meta&&!clock,"Capture already open");
    require(storage&&count==Protocol::capacity_words,"Capture storage extent");
    buffer=storage;words=count;stream=s;
    raw=std::fopen((std::string(archive)+".stages.bin").c_str(),"wx");
    require(raw!=nullptr,"Cannot create stage samples");
    meta=std::fopen((std::string(archive)+".stages.jsonl").c_str(),"wx");
    require(meta!=nullptr,"Cannot create stage metadata");
    int rate=0;check(hipDeviceGetAttribute(&rate,hipDeviceAttributeWallClockRate,0));
    require(rate>0,"Missing wall-clock rate");
    require(std::fprintf(meta,"{\"schema\":\"%s\",\"wall_clock_khz\":%d,\"capacity_words\":%zu,\"guard_words\":16,\"marks_per_wave\":%u,\"timer\":\"wall_clock64\",\"store_completion_sampled\":false}\n",Protocol::schema,rate,words,Protocol::marks)>0,
            "Cannot write timer identity");
    require(std::fflush(meta)==0,"Cannot flush timer identity");
    clock=std::fopen((std::string(archive)+".clock.jsonl").c_str(),"wx");
    require(clock!=nullptr,"Cannot create clock cross-check file");
  }
  void retain_clock(unsigned round,unsigned position,unsigned iterations,
                    double event_ms,uint64_t host_ns,const std::vector<uint64_t>&data) {
    require(raw&&meta&&clock&&buffer,"Capture not open");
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
    require(raw&&meta&&clock&&buffer,"Capture not open");
    check(hipMemsetAsync(buffer,0xff,(words+2*guard)*sizeof(uint64_t),stream));
  }
  void retain(unsigned kind,unsigned index,unsigned rows) {
    require(raw&&meta&&clock&&buffer,"Capture not open");
    // All samples and untouched guards/tails are retained before interpretation.
    const auto data=get(buffer,words+2*guard);
    const uint64_t header[4]={kind,index,rows,data.size()};
    require(std::fwrite(header,sizeof(header),1,raw)==1&&
            std::fwrite(data.data(),sizeof(uint64_t),data.size(),raw)==data.size()&&
            std::fflush(raw)==0,"Cannot retain complete stage samples");
    const std::size_t active=Protocol::active_words(rows);
    require(active>0&&active<=words&&active%Protocol::marks==0,"Stage capture capacity exceeded");
    for(std::size_t i=0;i<guard;++i)require(data[i]==UINT64_MAX,"Stage prefix guard changed");
    for(std::size_t i=guard+active;i<data.size();++i)
      require(data[i]==UINT64_MAX,"Stage tail/guard changed");
    for(std::size_t i=guard;i<guard+active;i+=Protocol::marks){
      require(data[i]>0&&data[i+Protocol::marks-1]!=UINT64_MAX&&
              data[i]<data[i+Protocol::marks-1],"Missing/empty marker span");
      for(unsigned j=1;j<Protocol::marks;++j)
        require(Protocol::strict_order?data[i+j-1]<data[i+j]:data[i+j-1]<=data[i+j],
                "Unordered wall-clock samples");
    }
  }
  void require_blank() {
    require(raw&&meta&&clock&&buffer,"Capture not open");
    // reset() is queued on the owned nonblocking stream. A default-stream
    // host copy does not retire that reset or a subsequent erroneous write.
    // Propagate completion failure before interpreting any buffer contents.
    check(hipStreamSynchronize(stream));
    for(auto value:get(buffer,words+2*guard))
      require(value==UINT64_MAX,"Rejected schedule wrote stage samples");
  }
  bool close() {
    bool ok=true;
    if(raw){ok=std::fclose(raw)==0;raw=nullptr;}
    if(meta){ok=(std::fclose(meta)==0)&&ok;meta=nullptr;}
    if(clock){ok=(std::fclose(clock)==0)&&ok;clock=nullptr;}
    buffer=nullptr;words=0;stream=nullptr;
    return ok;
  }
};

#endif
