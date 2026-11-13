#include <iostream>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <array>
#include <vector>
#include <sstream>
#include <cmath>
#include <fstream>
#include <numeric>
#include <iomanip>
#include <cstdlib> 

// Estructura para guardar los resultados de UNA corrida
struct RunResult {
    double totalTime = 0.0;
    double npv = 0.0;
    
    // Tiempos parciales (Hotspots) - Opcional si tu código aún los imprime
    double timeExchange = 0.0;
    double timeShiftAfter = 0.0;
    double timeShiftBefore = 0.0;
    bool success = false;
};

// Función auxiliar para ejecutar comando y capturar salida
std::string exec(const char* cmd) {
    std::array<char, 128> buffer;
    std::string result;
    std::unique_ptr<FILE, decltype(&pclose)> pipe(popen(cmd, "r"), pclose);
    if (!pipe) {
        throw std::runtime_error("popen() falló!");
    }
    while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
        result += buffer.data();
    }
    return result;
}

// Función auxiliar para buscar el valor numérico correcto
double extractValue(const std::string& line, const std::string& key) {
    size_t pos = line.find(key);
    if (pos != std::string::npos) {
        size_t colonPos = line.find(':', pos);
        if (colonPos != std::string::npos) {
            size_t startNum = line.find_first_of("0123456789.-", colonPos);
            if (startNum != std::string::npos) {
                size_t endNum = line.find_first_not_of("0123456789.eE+-", startNum);
                std::string numStr = line.substr(startNum, endNum - startNum);
                try {
                    return std::stod(numStr);
                } catch (...) {
                    return 0.0;
                }
            }
        }
    }
    return -1.0; 
}

// Función para calcular media y desviación estándar
void calculateStats(const std::vector<double>& data, double& mean, double& stdev) {
    if (data.empty()) {
        mean = 0.0;
        stdev = 0.0;
        return;
    }
    double sum = std::accumulate(data.begin(), data.end(), 0.0);
    mean = sum / data.size();

    double sq_sum = 0.0;
    for (double val : data) {
        sq_sum += (val - mean) * (val - mean);
    }
    stdev = (data.size() > 1) ? std::sqrt(sq_sum / (data.size() - 1)) : 0.0;
}

int main() {
    int n;
    std::cout << "--- BENCHMARK MINEPLAN (VERSION MATHEURISTICA) ---\n";
    std::cout << "Cuantas veces deseas ejecutar el programa?: ";
    std::cin >> n;

    if (n < 2) {
        std::cerr << "Se necesitan al menos 2 ejecuciones para calcular la desviacion estandar." << std::endl;
        return 1;
    }

    std::vector<RunResult> results;
    std::vector<double> v_time, v_npv, v_ex, v_sa, v_sb;

    for (int i = 0; i < n; ++i) {
        std::cout << "Corrida " << (i + 1) << "/" << n << "... " << std::flush;

        // Reseteamos la carpeta sensor de forma segura
        int sys_ret = std::system("rm -f sensor/result.txt");
        if(sys_ret != 0) { std::cerr << "Warning: Error limpiando archivo result.txt.\n"; }

        // Ejecutar programa (Usando el ejecutable correcto ./mineplan)
        std::string output = exec("./mineplan configuration/configuration.txt");

        RunResult res;
        std::stringstream ss(output);
        std::string line;

        while (std::getline(ss, line)) {
            // NUEVAS PALABRAS CLAVE BASADAS EN EL README
            if (line.find("Computation Time") != std::string::npos) 
                res.totalTime = extractValue(line, "Computation Time");
            
            if (line.find("Optimized Solution NPV") != std::string::npos) 
                res.npv = extractValue(line, "Optimized Solution NPV");

            // Mantenemos la búsqueda de hotspots por si tu código aún los tiene
            if (line.find("1. Exchange (N1):") != std::string::npos) 
                res.timeExchange = extractValue(line, ":");
            if (line.find("2. Shift-After (N2):") != std::string::npos) 
                res.timeShiftAfter = extractValue(line, ":");
            if (line.find("3. Shift-Before (N3):") != std::string::npos) 
                res.timeShiftBefore = extractValue(line, ":");
        }

        if (res.totalTime > 0.0) {
            res.success = true;
            results.push_back(res);
            v_time.push_back(res.totalTime);
            v_npv.push_back(res.npv);
            v_ex.push_back(res.timeExchange);
            v_sa.push_back(res.timeShiftAfter);
            v_sb.push_back(res.timeShiftBefore);

            std::cout << "OK! T: " << std::fixed << std::setprecision(2) << res.totalTime << "s | "
                      << "NPV: $" << std::setprecision(2) << res.npv << std::endl;
        } else {
            std::cout << "FALLO. Output no reconocido o ejecucion abortada.\n";
            std::cout << "Ultimas lineas del output:\n" 
                      << output.substr(output.length() > 300 ? output.length() - 300 : 0) << "\n";
        }
    }

    // Cálculos estadísticos
    double m_time, d_time, m_npv, d_npv, m_ex, d_ex, m_sa, d_sa, m_sb, d_sb;
    calculateStats(v_time, m_time, d_time);
    calculateStats(v_npv, m_npv, d_npv);
    calculateStats(v_ex, m_ex, d_ex);
    calculateStats(v_sa, m_sa, d_sa);
    calculateStats(v_sb, m_sb, d_sb);

    // Guardar reporte
    std::ofstream archivo("benchmark_results_final.txt");
    auto printBoth = [&](std::ostream& out) {
        out << "\n============================================\n";
        out << "       RESULTADOS FINALES (N=" << results.size() << ") \n";
        out << "============================================\n";
        out << std::fixed << std::setprecision(4);
        out << "1. TIEMPO DE CÓMPUTO TOTAL:\n   Media: " << m_time << " s\n   Desv. Estándar: (+/- " << d_time << " s)\n\n";
        
        out << "   >> Exchange N1:\n      Media: " << m_ex << " s\n      Desv. Estándar: (+/- " << d_ex << " s)\n";
        out << "   >> Shift-After N2:\n      Media: " << m_sa << " s\n      Desv. Estándar: (+/- " << d_sa << " s)\n";
        out << "   >> Shift-Before N3:\n      Media: " << m_sb << " s\n      Desv. Estándar: (+/- " << d_sb << " s)\n\n";
        
        out << std::fixed << std::setprecision(2);
        out << "2. NPV OPTIMIZADO:\n   Media: $" << m_npv << "\n   Desv. Estándar: (+/- $" << d_npv << ")\n";
        out << "============================================\n";
    };

    printBoth(std::cout);
    printBoth(archivo);
    
    // Guardar tabla detallada tipo CSV (ideal para Excel/Python)
    archivo << "\n\nCorrida,Tiempo_Total(s),NPV,Exchange_N1(s),Shift-After_N2(s),Shift-Before_N3(s)\n";
    archivo << std::fixed << std::setprecision(2); 
    for(size_t i=0; i<results.size(); i++) {
        archivo << (i+1) << "," << results[i].totalTime << "," << results[i].npv 
                << "," << results[i].timeExchange << "," << results[i].timeShiftAfter << "," << results[i].timeShiftBefore << "\n";
    }
    archivo.close();
    std::cout << "\nReporte guardado en 'benchmark_results_final.txt'.\n";

    return 0;
}
