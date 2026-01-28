#include <iostream>
#include <fmt/core.h>
#include <mpi.h>
#include <fstream>
#include <string>
#include <vector>
#include <memory>
#include <climits>
#include "calcular_frecuencias_promedio_min_max.h"

std::vector<int> read_file()
{
    std::fstream fs("datos.txt", std::ios::in);
    std::string line;
    std::vector<int> ret;
    while (std::getline(fs, line))
    {
        ret.push_back(std::stoi(line));
    }
    fs.close();
    return ret;
}

int main(int argc, char **argv)
{
    // Initialize MPI
    MPI_Init(&argc, &argv);
    int rank, nproc;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);

    int padding = 0;
    int row_alloc;
    int row_per_proc;

    std::unique_ptr<int[]> datos_buffer;
    std::unique_ptr<int[]> frecuencias_buffer;
    std::unique_ptr<double[]> promedios_buffer;
    std::unique_ptr<int[]> minimos_buffer;
    std::unique_ptr<int[]> maximos_buffer;

    std::unique_ptr<int[]> frecuencias_local;
    std::unique_ptr<double[]> promedios_local;
    std::unique_ptr<int[]> minimos_local;
    std::unique_ptr<int[]> maximos_local;
    std::vector<int> datos;
    // lectura y distribucion de datos
    if (rank == 0)
    {
        datos = read_file();
        fmt::print("Datos leidos correctamente {}.\n", datos.size());

        row_alloc = datos.size();
        fmt::print("Cantidad de datos leidos: {}\n", datos.size());
        if (datos.size() % nproc != 0)
        {
            int delta = std::ceil(datos.size() * 1.0 / nproc);
            row_alloc = delta * nproc;
            padding = row_alloc - datos.size();
            fmt::print("Padding: {}, Row alloc: {}\n", padding, row_alloc);
        }
        row_per_proc = row_alloc / nproc;
        datos.resize(row_alloc, 0);
        datos_buffer = std::make_unique<int[]>(row_alloc);
        std::memcpy(datos_buffer.get(), datos.data(), sizeof(int) * row_alloc);
        frecuencias_buffer = std::make_unique<int[]>(101 * nproc);
        promedios_buffer = std::make_unique<double[]>(nproc);
        minimos_buffer = std::make_unique<int[]>(nproc);
        maximos_buffer = std::make_unique<int[]>(nproc);
    }
    
    // Broadcast de variables de control a todos los procesos
    MPI_Bcast(&row_alloc, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&row_per_proc, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&padding, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    // Allocar buffer en procesos que no son rank 0
    if (rank != 0)
    {
        datos_buffer = std::make_unique<int[]>(row_alloc);
    }
    
    // Broadcast de datos a todos los procesos
    MPI_Bcast(datos_buffer.get(), row_alloc, MPI_INT, 0, MPI_COMM_WORLD);
    fmt::print("Proceso {} recibio los datos. Row per proc: {}\n", rank, row_per_proc);

    // calculos locales usando comunicacion punto a punto usando buffers locales y los metodos de mpi MPI_send y Recv
    frecuencias_local =  std::make_unique<int[]>(101);
    std::memset(frecuencias_local.get(), 0, sizeof(int) * 101);
    promedios_local = std::make_unique<double[]>(1);
    std::memset(promedios_local.get(), 0, sizeof(double));
    minimos_local = std::make_unique<int[]>(1);
    std::memset(minimos_local.get(), 0, sizeof(int));
    maximos_local = std::make_unique<int[]>(1);
    std::memset(maximos_local.get(), 0, sizeof(int));
    int inicio = rank * row_per_proc;
    int fin = inicio + row_per_proc;
    calcular_tabla_frecuencias(datos_buffer.get(), inicio, fin, frecuencias_local.get());
    clacular_promedio(datos_buffer.get(), inicio, fin, promedios_local.get());
    calcular_minimo_maximo(datos_buffer.get(), inicio, fin, minimos_local.get(), maximos_local.get());

    // recoleccion de resultados usando comunicacion punto a punto
    if (rank ==0)
    {
        for (int proc =1; proc < nproc; ++proc)
        {
            MPI_Recv(&frecuencias_buffer[proc * 101], 101, MPI_INT, proc, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&promedios_buffer[proc], 1, MPI_DOUBLE, proc, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&minimos_buffer[proc], 1, MPI_INT, proc, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&maximos_buffer[proc], 1, MPI_INT, proc, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        // agregar resultados del proceso 0
        std::memcpy(&frecuencias_buffer[0], frecuencias_local.get(), sizeof(int) * 101);
        promedios_buffer[0] = promedios_local[0];
        minimos_buffer[0] = minimos_local[0];
        maximos_buffer[0] = maximos_local[0];
    } else
    {
        MPI_Send(frecuencias_local.get(), 101, MPI_INT, 0, 0, MPI_COMM_WORLD);
        MPI_Send(promedios_local.get(), 1, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
        MPI_Send(minimos_local.get(), 1, MPI_INT, 0, 2, MPI_COMM_WORLD);
        MPI_Send(maximos_local.get(), 1, MPI_INT, 0, 3, MPI_COMM_WORLD);
    }
    // impresion de resultados finales
    if (rank == 0)
    {
        // calcular tabla de frecuencias final (sin contar padding)
        std::vector<int> frecuencias_final(101,0);
        for (int proc =0; proc < nproc; ++proc)
        {
            for (int i =0; i <=100; ++i)
            {
                frecuencias_final[i] += frecuencias_buffer[proc * 101 + i];
            }
        }
        // Restar los ceros de padding
        frecuencias_final[0] -= padding;
        
        fmt::print("Tabla de frecuencias:\n");
        for (int i =0; i <=100; ++i)
        {
            if (frecuencias_final[i] > 0)  // Solo mostrar valores que aparecen
                fmt::print("Valor {}: {}\n", i, frecuencias_final[i]);
        }
        // calcular promedio final (sin padding)
        double suma_total =0.0;
        for (int proc =0; proc < nproc; ++proc)
        {
            suma_total += promedios_buffer[proc];
        }
        double promedio_final = suma_total / (row_alloc - padding);
        fmt::print("Promedio final: {:.2f}\n", promedio_final);
        // calcular minimo y maximo final (ignorando padding)
        int minimo_final = INT_MAX;
        int maximo_final = INT_MIN;
        for (int proc =0; proc < nproc; ++proc)
        {
            // Solo considerar si el proceso tiene datos válidos (no es solo padding)
            if (minimos_buffer[proc] != 0 || proc == 0)  // Proceso 0 siempre tiene datos válidos
            {
                if (minimos_buffer[proc] < minimo_final)
                    minimo_final = minimos_buffer[proc];
            }
            if (maximos_buffer[proc] > maximo_final)
                maximo_final = maximos_buffer[proc];
        }
        fmt::print("Minimo final: {}\n", minimo_final);
        fmt::print("Maximo final: {}\n", maximo_final);
    }
    

    std::cout.flush();

    MPI_Finalize();

    return 0;
}