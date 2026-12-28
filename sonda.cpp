// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2026 Miguel Elías Flores
// Ensayo de una sola variante. No accede a los sensores del anfitrión.
#define VIDA_SOLO 4,128,4096,1,0,1,0
#include "vida.hpp"
#include <chrono>
#include <iostream>
#include <memory>
#include <sched.h>
#include <thread>
#include <time.h>

namespace {
constexpr int FILAS = 512, K = 4096, SERIE = 1;
constexpr vida::P alternativa{VIDA_SOLO};
using Reloj = std::chrono::steady_clock;
using namespace std::chrono;
using I = std::int64_t;
using namespace vida;

I pared() {return duration_cast<microseconds>(system_clock::now().time_since_epoch()).count();}
I ns(Reloj::time_point t) {return duration_cast<nanoseconds>(Reloj::now()-t).count();}
I hilo() {
    timespec t{};
    if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t))throw std::runtime_error("reloj");
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
void comprobar(bool b,const char* m) {if(!b)throw std::runtime_error(m);}
template<class... T> void nota(const T&... v) {
    std::cout<<pared()<<" VIDA2";
    ((std::cout<<" "<<v),...);std::cout<<std::endl;
}
int fijar() {
    cpu_set_t cpus;
    comprobar(sched_getaffinity(0,sizeof(cpus),&cpus)==0,"afinidad");
    for(int i=0;i<CPU_SETSIZE;i++)if(CPU_ISSET(i,&cpus)) {
        CPU_ZERO(&cpus);CPU_SET(i,&cpus);
        comprobar(sched_setaffinity(0,sizeof(cpus),&cpus)==0,"fijacion");
        comprobar(sched_getcpu()==i,"nucleo");
        return i;
    }
    throw std::runtime_error("sin_cpu");
}

using Entrada=std::vector<std::uint8_t>;
using Salida=std::vector<std::int32_t>;
struct Casos {
    Datos d;
    std::array<Entrada,4> muestras;
    std::array<Salida,4> patron;
    explicit Casos(unsigned seed):d(FILAS,K,seed) {
        std::mt19937 gen(seed+9);
        std::vector<std::int8_t> fila(K);
        for(int q=0;q<4;q++) {
            muestras[q].resize(lote*K);
            for(auto& b:muestras[q])b=std::uint8_t(gen());
            patron[q].resize(lote*FILAS);
        }
        // Referencia escalar. Cada índice abarca tres bits, sin aproximar.
        for(int r=0;r<FILAS;r++) {
            auto src=d.w3.data()+r*K/8*3;
            for(int j=0;j<K;j+=8,src+=3) {
                const unsigned u=unsigned(src[0])+(unsigned(src[1])<<8)+(unsigned(src[2])<<16);
                for(int h=0;h<8;h++)fila[j+h]=std::int8_t(2*int((u>>(h*3))&7)-7);
            }
            for(int q=0;q<4;q++)for(int v=0;v<lote;v++) {
                int total=0;
                for(int j=0;j<K;j++)total+=int(muestras[q][K*v+j])*int(fila[j]);
                patron[q][v*FILAS+r]=total;
            }
        }
    }
    std::unique_ptr<Motor> crear(bool b) {
        if(b)return std::make_unique<Motor>(d,alternativa);
        return std::make_unique<Motor>(d);
    }
    void lote_verificado(Motor& m,int j) {
        const int q=j%4;
        std::copy(muestras[q].begin(),muestras[q].end(),d.x.begin());
        m.procesar();
        comprobar(m.y==patron[q],"salida");
    }
};
I p95(std::vector<I>& datos) {
    std::sort(datos.begin(),datos.end());
    return datos.at((95*datos.size()+99)/100-1);
}
I calibrar(Casos& c,Motor& m) {
    std::vector<I> muestras;
    for(int t=0;t<6;t++) {
        auto reloj=Reloj::now();
        int n=0;
        do{c.lote_verificado(m,n++);}while(ns(reloj)<125000000);
        if(t)muestras.push_back(ns(reloj)/n);
    }
    std::sort(muestras.begin(),muestras.end());
    return muestras[2];
}
// Cada par de competición contiene un A y un B. El control nulo contiene dos A.
std::string agenda(int pares, int controles, std::mt19937& g) {
    std::string orden(pares/2,'A');orden.append(pares/2,'B');
    std::shuffle(orden.begin(),orden.end(),g);
    for(int i=0;i<controles;i++)orden.insert(i*(pares/controles+1)+1,1,'N');
    return orden;
}
bool lado(char letra,int posicion) {
    return letra=='N'?false:(letra=='B')!=(posicion==1);
}
void velocidad(Casos& datos,Motor& motor,int n,int par,int pos,char codigo) {
    std::vector<I> latencias;latencias.reserve(n);
    for(int i=0;i<4;i++)datos.lote_verificado(motor,i);
    const auto ini=Reloj::now();
    const I h0=hilo();
    for(int j=0;j<n;j++){
        const auto t=Reloj::now();
        datos.lote_verificado(motor,j);
        latencias.push_back(ns(t));
    }
    const I cpu=hilo()-h0,t=ns(ini);
    nota("LIBRE",par,pos,codigo,n,t,cpu,p95(latencias));
}
void servicio(Casos& datos,int n,int par,int pos,char codigo,int cpu) {
    const bool b=lado(codigo,pos);
    comprobar(sched_getcpu()==cpu,"migracion");
    nota("REPOSO",par,pos,codigo);
    std::this_thread::sleep_for(seconds(24));
    nota("INICIO",par,pos,codigo,n);
    const auto t=Reloj::now();
    const I h0=hilo();
    auto motor=datos.crear(b);
    const I inicio=ns(t);
    int tardias=0;
    I peor=0;
    std::vector<I> duraciones;
    duraciones.reserve(100);
    for(int j=0;j<100;j++){
        const auto antes=Reloj::now();
        for(int i=0;i<n;i++)datos.lote_verificado(*motor,j*n+i);
        duraciones.push_back(ns(antes));
        const auto limite=t+milliseconds(240*(j+1));
        const I diferencia=duration_cast<nanoseconds>(Reloj::now()-limite).count();
        if(diferencia>0){tardias++;peor=std::max(peor,diferencia);}
        std::this_thread::sleep_until(limite);
        comprobar(ns(t)<31000000000LL,"servicio_inviable");
    }
    const auto hh=hilo()-h0,dt=ns(t);
    nota("FIN",par,pos,codigo,n*100,dt,hh,p95(duraciones),tardias,peor,inicio);
    comprobar(sched_getcpu()==cpu,"migracion");
}
} // namespace

int main(){
    try{
        const int cpu=fijar();
        std::mt19937 g(680331+SERIE*1107);
        const std::string libre=agenda(16,4,g), termica=agenda(8,4,g);
        nota("PLAN",SERIE,FILAS,K,cpu,libre,termica);
        Casos d(874301+SERIE*1321);
        const auto t=Reloj::now();auto a=d.crear(false);const I creaA=ns(t);
        const auto u=Reloj::now();auto b=d.crear(true);const I creaB=ns(u);
        for(int j=0;j<4;j++){d.lote_verificado(*a,j);d.lote_verificado(*b,j);}
        const I ca=calibrar(d,*a),cb=calibrar(d,*b);
        const I lento=std::max(ca,cb);
        comprobar(lento>1000 && lento<80000000,"calibracion");
        const int n=std::max(1,int(134400000/lento));
        const int nLibre=std::max(8,int(500000000/lento));
        nota("CAL",ca,cb,n,nLibre,creaA,creaB,d.d.bytes(),a->bytes(),b->bytes());
        for(int i=0;i<int(libre.size());i++)for(int j=0;j<2;j++)
            velocidad(d,lado(libre[i],j)?*b:*a,nLibre,i,j,libre[i]);
        a.reset();b.reset();
        nota("SERIE",termica);
        for(int i=0;i<int(termica.size());i++)for(int j=0;j<2;j++)
            servicio(d,n,i,j,termica[i],cpu);
        nota("COMPLETA",SERIE,n*2400,nLibre*40);
    }catch(const std::exception& e){
        nota("INTERRUMPIDA",e.what());
        return 1;
    }
}
