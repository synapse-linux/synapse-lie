// SPDX-License-Identifier: MIT
// Exact selected adapter Run with the owned C17 graph controller.
bool Executor::Run(Session& session, std::uint64_t key, bool graph,
                   const std::function<bool()>& body, std::string* error_msg,
                   bool synchronize) const {
  struct Body {const std::function<bool()> *call;std::string *error;};
  Body context{&body,error_msg};
  const auto enqueue=[](void *raw,lie_error *error)->lie_status {
    auto &body=*static_cast<Body*>(raw);
    try {
      if((*body.call)())return LIE_OK;
      if(error)snprintf(error->message,sizeof(error->message),"%s",
          body.error?body.error->c_str():"GPU forward body failed");
    } catch(const std::exception &ex) {
      if(error)snprintf(error->message,sizeof(error->message),"%s",ex.what());
    } catch(...) {
      if(error)snprintf(error->message,sizeof(error->message),"GPU forward body exception");
    }
    return LIE_BACKEND_FAILED;
  };
  lie_error error{};
  if(lie_gpu_graphs_run(session.graphs_,key,graph,enqueue,&context,synchronize,&error)==LIE_OK)
    return true;
  AssignError(error_msg,error.message);return false;
}
