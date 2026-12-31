#pragma once
namespace ex5 {
namespace fs=std::filesystem;
inline int interval(const char *key,int def){
    auto v=getenv(key);
    return v?int(std::max<long>(1,std::min<long>(3600000,strtol(v,nullptr,10)))):def;
}
inline fs::path directory(){
    try{
        fs::path path;
        if(auto v=getenv("EX9_STATE_DIR"))path=v;
#ifdef _WIN32
        else if(auto v=_wgetenv(L"LOCALAPPDATA"))path=fs::path(v)/"NUC-Acer-Expert"/"096";
#endif
        if(path.empty()||!path.is_absolute())return {};
        fs::create_directories(path);
        if(fs::is_symlink(path))return {};
        return path;
    }catch(...){return {};}
}
template<class F> bool save(const std::string &name,F write){
    try{
        auto dir=directory();if(dir.empty())return false;
        auto dest=dir/name,tmp=dir/(name+".tmp."+std::to_string(us()));
        std::ofstream out(tmp,std::ios::binary|std::ios::trunc);
        if(!out)return false;
        write(out);out.close();
        if(out){
#ifdef _WIN32
            if(MoveFileExW(tmp.c_str(),dest.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))return true;
#else
            std::error_code ec;fs::rename(tmp,dest,ec);if(!ec)return true;
#endif
        }
        fs::remove(tmp);
    }catch(...){}
    return false;
}
inline int hint(const std::string &name){
    try{
        auto dir=directory();if(dir.empty())return 0;
        int n=0;std::ifstream in(dir/name);if(in>>n)return n;
    }catch(...){}
    return 0;
}
inline void remember(const std::string &name,int n){
    save(name,[&](std::ostream &o){o<<n<<'\n';});
}
inline std::string profile(const Request &r){
    return "gpu-"+std::to_string(r.layer)+"-"+std::to_string(r.dim)+"-"+std::to_string(r.ff)+"-"+
        std::to_string(r.bits[0]*100+r.bits[1]*10+r.bits[2])+".txt";
}
}
