// =====================================================================================
// trace_mejor_permutacion.cpp
//
// Traza y audita con maximo detalle cada movimiento de la Mejor Permutacion Fija
// (Permutacion 6: [Shift-Before, Shift-After, Exchange]) sobre configuration1.txt
//
// Registra:
//  - Cada ciclo (K = 1 .. 11)
//  - Cada macro-operador (SB, SA, E)
//  - Cada movimiento individual (Bloque ID, coordenadas X,Y,Z, periodo origen -> destino)
//  - VAN antes, VAN despues, Delta exacto
//  - Si aporto mejora estricta, empate (Delta = 0), o si fue un Pass-Through (no-op)
//  - Estado de los periodos activos (VisitPeriodInNeighbourhood)
// =====================================================================================

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <limits>
#include <forward_list>
#include "DataStructures.hpp"
#include "LoadAndSaveData.hpp"
#include "ProcessingOptimizer.hpp"
#include "Optimization.hpp"

// Thread-local optimizer para OpenMP
static thread_local ProcessingOptimizer* threadLocalOpt = nullptr;
static thread_local DataStructures* threadLocalData = nullptr;

struct MoveRecord {
    int ciclo;
    std::string opName;
    int period;
    int blockId;
    int blockId2; // para exchange
    int x, y, z;
    double npvBefore;
    double npvAfter;
    double delta;
    std::string classification; // "MEJORA ESTRICTA", "EMPATE (Delta=0)", "MICRO-GANANCIA"
};

int main(int argc, char** argv) {
    std::string configFile = "configuration/configuration1.txt";
    if (argc >= 2) {
        configFile = argv[1];
    }

    std::cout << "###########################################################################\n";
    std::cout << "##                                                                       ##\n";
    std::cout << "##     TRAZABILIDAD EXHAUSTIVA: MEJOR PERMUTACION FIJA [SB, SA, E]       ##\n";
    std::cout << "##     Instancia: " << configFile << "\n";
    std::cout << "##                                                                       ##\n";
    std::cout << "###########################################################################\n\n";

    auto tInicioTotal = std::chrono::high_resolution_clock::now();

    // 1. Cargar datos
    DataStructures data;
    LoadAndSaveData files(&data);
    files.LoadConfiguration(configFile);
    if (stoi((*data.GetConfiguration())["NumberOfScenarios"]) == 1) {
        files.LoadOreBodyForValidation(0);
    } else {
        files.LoadOreBody();
    }
    data.Initializing();
    files.Validation();

    ProcessingOptimizer optInstance(&data);
    optInstance.InitializeGlobalProcessingState();

    Optimization opt(&data, &optInstance);

    int numPeriods = stoi((*data.GetConfiguration()).at("NumberOfPeriods"));
    double umbralRelativo = 0.000001; // 1e-6

    // Banderas y arreglos de periodos del algoritmo clasico de Aldo
    bool VisitNeighbourhood1 = true, VisitNeighbourhood2 = true, VisitNeighbourhood3 = true;
    std::vector<bool> VisitPeriod1(numPeriods + 1, true); // Exchange
    std::vector<bool> VisitPeriod2(numPeriods + 1, true); // Shift-After
    std::vector<bool> VisitPeriod3(numPeriods + 1, true); // Shift-Before

    std::vector<MoveRecord> allMoves;
    int totalPassThroughs = 0;
    int totalStrictImprovements = 0;
    int totalTies = 0;

    int passesWithoutImprovement = 0;
    int maxPasses = 3;
    int cicloNum = 0;
    int kCiclo = 0;

    double npvInicial = *data.GetNPV();
    std::cout << "===========================================================================\n";
    std::cout << "ESTADO INICIAL:\n";
    std::cout << "  NPV Inicial de la Solucion: $" << std::fixed << std::setprecision(2) << npvInicial << "\n";
    std::cout << "  Numero de Periodos: " << numPeriods << "\n";
    std::cout << "  Secuencia VND Fija: [Shift-Before (3) -> Shift-After (2) -> Exchange (1)]\n";
    std::cout << "===========================================================================\n\n";

    do {
        cicloNum++;
        bool solutionHasImprovedInCycle = false;

        std::cout << "\n" << std::string(80, '=') << "\n";
        std::cout << ">>> INICIO DEL CICLO " << cicloNum << " | NPV al iniciar ciclo: $" 
                  << std::fixed << std::setprecision(2) << *data.GetNPV() << "\n";
        std::cout << std::string(80, '=') << "\n";

        // Secuencia 6: [3=SB, 2=SA, 1=E]
        for (int opCode : {3, 2, 1}) {
            std::string opName = (opCode == 3 ? "Shift-Before" : (opCode == 2 ? "Shift-After" : "Exchange"));
            bool visitThis = (opCode == 3 ? VisitNeighbourhood3 : (opCode == 2 ? VisitNeighbourhood2 : VisitNeighbourhood1));

            std::cout << "\n---------------------------------------------------------------------------\n";
            std::cout << "  Operador: [" << opName << "] (Codigo " << opCode << ")\n";
            std::cout << "---------------------------------------------------------------------------\n";

            if (!visitThis) {
                std::cout << "  >> OMITIDO EN ESTE CICLO: La bandera VisitNeighbourhood es FALSE.\n";
                std::cout << "     (Ningun operador anterior reactivo esta vecindad con mejoras).\n";
                continue;
            }

            // Marcar vecindad como visitada
            if (opCode == 3) VisitNeighbourhood3 = false;
            else if (opCode == 2) VisitNeighbourhood2 = false;
            else if (opCode == 1) VisitNeighbourhood1 = false;

            bool macroImproved = false;
            int movesInNeighbourhood = 0;
            double npvAntesDeEntrar = *data.GetNPV();

            auto tInicioOp = std::chrono::high_resolution_clock::now();

            // =================================================================
            // CASO OP = 3 (Shift-Before)
            // =================================================================
            if (opCode == 3) {
                bool sbImprovedInPass = false;
                int sbPass = 0;
                do {
                    sbPass++;
                    sbImprovedInPass = false;

                    for (int p = 1; p <= numPeriods; p++) {
                        if (!VisitPeriod3[p]) {
                            // Periodo apagado
                            continue;
                        }

                        double candidateObj = -std::numeric_limits<double>::infinity();
                        MineBlock* candidateBlock = nullptr;

                        std::vector<MineBlock*> blocks((*data.GetBlocksInPeriod())[p].begin(),
                                                       (*data.GetBlocksInPeriod())[p].end());

                        std::vector<double> objResults(blocks.size(), -std::numeric_limits<double>::infinity());

                        #pragma omp parallel for schedule(dynamic)
                        for (int idx = 0; idx < (int)blocks.size(); idx++) {
                            if (!threadLocalOpt || threadLocalData != &data) {
                                delete threadLocalOpt;
                                threadLocalOpt = new ProcessingOptimizer(&data);
                                threadLocalData = &data;
                            }
                            objResults[idx] = opt.TestShiftBefore(
                                (*data.GetOreBody())[blocks[idx]->XIndex][blocks[idx]->YIndex][blocks[idx]->ZIndex],
                                *threadLocalOpt);
                        }

                        for (int idx = 0; idx < (int)blocks.size(); idx++) {
                            if (objResults[idx] >= candidateObj) {
                                candidateObj = objResults[idx];
                                candidateBlock = blocks[idx];
                            }
                        }

                        double currentNPV = *data.GetNPV();

                        if (candidateObj >= currentNPV && candidateBlock != nullptr) {
                            double delta = candidateObj - currentNPV;
                            bool isStrict = (delta > currentNPV * umbralRelativo);

                            MoveRecord rec;
                            rec.ciclo = cicloNum;
                            rec.opName = "Shift-Before";
                            rec.period = p;
                            rec.blockId = candidateBlock->ConsecutivePosition;
                            rec.blockId2 = -1;
                            rec.x = candidateBlock->XIndex;
                            rec.y = candidateBlock->YIndex;
                            rec.z = candidateBlock->ZIndex;
                            rec.npvBefore = currentNPV;
                            rec.npvAfter = candidateObj;
                            rec.delta = delta;

                            if (isStrict) {
                                rec.classification = "MEJORA ESTRICTA";
                                totalStrictImprovements++;
                                solutionHasImprovedInCycle = true;
                                sbImprovedInPass = true;
                                macroImproved = true;
                                *data.GetNPV() = candidateObj;
                            } else if (std::abs(delta) < 1e-9) {
                                rec.classification = "EMPATE (Delta=$0.00)";
                                totalTies++;
                            } else {
                                rec.classification = "MICRO-GANANCIA (Delta < Umbral $70)";
                            }

                            allMoves.push_back(rec);
                            movesInNeighbourhood++;

                            std::cout << "    [MOVIMIENTO " << movesInNeighbourhood << "] P" << p << " -> P" << (p-1)
                                      << " | Bloque ID " << std::setw(5) << rec.blockId 
                                      << " (X=" << rec.x << ", Y=" << rec.y << ", Z=" << rec.z << ")"
                                      << " | $" << std::fixed << std::setprecision(2) << rec.npvBefore
                                      << " -> $" << rec.npvAfter
                                      << " | Delta: " << (delta >= 0 ? "+$" : "-$") << std::abs(delta)
                                      << " [" << rec.classification << "]\n";

                            opt.ExecuteShiftBefore(*candidateBlock);

                            // Reactivar vecinos
                            VisitNeighbourhood1 = true;
                            VisitNeighbourhood2 = true;
                            if (p > 0) {
                                VisitPeriod1[p - 1] = true;
                                VisitPeriod2[p - 1] = true;
                                VisitPeriod3[p - 1] = true;
                            }
                            VisitPeriod1[p] = true;
                            VisitPeriod2[p] = true;
                            VisitPeriod3[p] = true;
                            if (p < numPeriods) {
                                VisitPeriod1[p + 1] = true;
                                VisitPeriod2[p + 1] = true;
                                VisitPeriod3[p + 1] = true;
                            }
                        } else {
                            // Sin mejora en este periodo -> APAGAR PERIODO
                            VisitPeriod3[p] = false;
                        }
                    }
                } while (sbImprovedInPass);
            }

            // =================================================================
            // CASO OP = 2 (Shift-After)
            // =================================================================
            else if (opCode == 2) {
                bool saImprovedInPass = false;
                int saPass = 0;
                do {
                    saPass++;
                    saImprovedInPass = false;

                    for (int p = numPeriods - 1; p >= 0; p--) {
                        if (!VisitPeriod2[p]) {
                            continue;
                        }

                        double candidateObj = -std::numeric_limits<double>::infinity();
                        MineBlock* candidateBlock = nullptr;

                        std::vector<MineBlock*> blocks((*data.GetBlocksInPeriod())[p].begin(),
                                                       (*data.GetBlocksInPeriod())[p].end());

                        std::vector<double> objResults(blocks.size(), -std::numeric_limits<double>::infinity());

                        #pragma omp parallel for schedule(dynamic)
                        for (int idx = 0; idx < (int)blocks.size(); idx++) {
                            if (!threadLocalOpt || threadLocalData != &data) {
                                delete threadLocalOpt;
                                threadLocalOpt = new ProcessingOptimizer(&data);
                                threadLocalData = &data;
                            }
                            objResults[idx] = opt.TestShiftAfter(
                                (*data.GetOreBody())[blocks[idx]->XIndex][blocks[idx]->YIndex][blocks[idx]->ZIndex],
                                *threadLocalOpt);
                        }

                        for (int idx = 0; idx < (int)blocks.size(); idx++) {
                            if (objResults[idx] >= candidateObj) {
                                candidateObj = objResults[idx];
                                candidateBlock = blocks[idx];
                            }
                        }

                        double currentNPV = *data.GetNPV();

                        if (candidateObj >= currentNPV && candidateBlock != nullptr) {
                            double delta = candidateObj - currentNPV;
                            bool isStrict = (delta > currentNPV * umbralRelativo);

                            MoveRecord rec;
                            rec.ciclo = cicloNum;
                            rec.opName = "Shift-After";
                            rec.period = p;
                            rec.blockId = candidateBlock->ConsecutivePosition;
                            rec.blockId2 = -1;
                            rec.x = candidateBlock->XIndex;
                            rec.y = candidateBlock->YIndex;
                            rec.z = candidateBlock->ZIndex;
                            rec.npvBefore = currentNPV;
                            rec.npvAfter = candidateObj;
                            rec.delta = delta;

                            if (isStrict) {
                                rec.classification = "MEJORA ESTRICTA";
                                totalStrictImprovements++;
                                solutionHasImprovedInCycle = true;
                                saImprovedInPass = true;
                                macroImproved = true;
                                *data.GetNPV() = candidateObj;
                            } else if (std::abs(delta) < 1e-9) {
                                rec.classification = "EMPATE (Delta=$0.00)";
                                totalTies++;
                            } else {
                                rec.classification = "MICRO-GANANCIA (Delta < Umbral $70)";
                            }

                            allMoves.push_back(rec);
                            movesInNeighbourhood++;

                            std::cout << "    [MOVIMIENTO " << movesInNeighbourhood << "] P" << p << " -> P" << (p+1)
                                      << " | Bloque ID " << std::setw(5) << rec.blockId 
                                      << " (X=" << rec.x << ", Y=" << rec.y << ", Z=" << rec.z << ")"
                                      << " | $" << std::fixed << std::setprecision(2) << rec.npvBefore
                                      << " -> $" << rec.npvAfter
                                      << " | Delta: " << (delta >= 0 ? "+$" : "-$") << std::abs(delta)
                                      << " [" << rec.classification << "]\n";

                            opt.ExecuteShiftAfter(*candidateBlock);

                            VisitNeighbourhood1 = true;
                            VisitNeighbourhood3 = true;
                            if (p > 0) {
                                VisitPeriod1[p - 1] = true;
                                VisitPeriod2[p - 1] = true;
                                VisitPeriod3[p - 1] = true;
                            }
                            VisitPeriod1[p] = true;
                            VisitPeriod2[p] = true;
                            VisitPeriod3[p] = true;
                            if (p < numPeriods) {
                                VisitPeriod1[p + 1] = true;
                                VisitPeriod2[p + 1] = true;
                                VisitPeriod3[p + 1] = true;
                            }
                        } else {
                            VisitPeriod2[p] = false;
                        }
                    }
                } while (saImprovedInPass);
            }

            // =================================================================
            // CASO OP = 1 (Exchange)
            // =================================================================
            else if (opCode == 1) {
                bool exImprovedInPass = false;
                int exPass = 0;
                do {
                    exPass++;
                    exImprovedInPass = false;

                    for (int p = 0; p < numPeriods; p++) {
                        if (!VisitPeriod1[p]) {
                            continue;
                        }

                        double candidateObj = -std::numeric_limits<double>::infinity();
                        MineBlock* candidateB1 = nullptr;
                        MineBlock* candidateB2 = nullptr;

                        std::forward_list<MineBlock*> postList, expList;
                        opt.MakePostponableMineBlockList(p, postList);
                        opt.MakeExpeditableMineBlockList(p + 1, expList);

                        std::vector<MineBlock*> postBlocks(postList.begin(), postList.end());
                        std::vector<MineBlock*> expBlocks(expList.begin(), expList.end());

                        for (size_t i = 0; i < postBlocks.size(); i++) {
                            MineBlock* b1 = postBlocks[i];
                            std::vector<double> objResults(expBlocks.size(), -std::numeric_limits<double>::infinity());

                            #pragma omp parallel for schedule(dynamic)
                            for (int j = 0; j < (int)expBlocks.size(); j++) {
                                if (!threadLocalOpt || threadLocalData != &data) {
                                    delete threadLocalOpt;
                                    threadLocalOpt = new ProcessingOptimizer(&data);
                                    threadLocalData = &data;
                                }
                                objResults[j] = opt.TestExchange(
                                    (*data.GetOreBody())[b1->XIndex][b1->YIndex][b1->ZIndex],
                                    (*data.GetOreBody())[expBlocks[j]->XIndex][expBlocks[j]->YIndex][expBlocks[j]->ZIndex],
                                    *threadLocalOpt);
                            }

                            for (int j = 0; j < (int)expBlocks.size(); j++) {
                                if (objResults[j] >= candidateObj) {
                                    candidateObj = objResults[j];
                                    candidateB1 = b1;
                                    candidateB2 = expBlocks[j];
                                }
                            }
                        }

                        double currentNPV = *data.GetNPV();

                        if (candidateObj >= currentNPV && candidateB1 != nullptr && candidateB2 != nullptr) {
                            double delta = candidateObj - currentNPV;
                            bool isStrict = (delta > currentNPV * umbralRelativo);

                            MoveRecord rec;
                            rec.ciclo = cicloNum;
                            rec.opName = "Exchange";
                            rec.period = p;
                            rec.blockId = candidateB1->ConsecutivePosition;
                            rec.blockId2 = candidateB2->ConsecutivePosition;
                            rec.x = candidateB1->XIndex;
                            rec.y = candidateB1->YIndex;
                            rec.z = candidateB1->ZIndex;
                            rec.npvBefore = currentNPV;
                            rec.npvAfter = candidateObj;
                            rec.delta = delta;

                            if (isStrict) {
                                rec.classification = "MEJORA ESTRICTA";
                                totalStrictImprovements++;
                                solutionHasImprovedInCycle = true;
                                exImprovedInPass = true;
                                macroImproved = true;
                                *data.GetNPV() = candidateObj;
                            } else if (std::abs(delta) < 1e-9) {
                                rec.classification = "EMPATE (Delta=$0.00)";
                                totalTies++;
                            } else {
                                rec.classification = "MICRO-GANANCIA (Delta < Umbral $70)";
                            }

                            allMoves.push_back(rec);
                            movesInNeighbourhood++;

                            std::cout << "    [MOVIMIENTO " << movesInNeighbourhood << "] Intercambio P" << p << "<->P" << (p+1)
                                      << " | B1=" << rec.blockId << " y B2=" << rec.blockId2
                                      << " | $" << std::fixed << std::setprecision(2) << rec.npvBefore
                                      << " -> $" << rec.npvAfter
                                      << " | Delta: " << (delta >= 0 ? "+$" : "-$") << std::abs(delta)
                                      << " [" << rec.classification << "]\n";

                            opt.ExecuteExchange(*candidateB1, *candidateB2);

                            VisitNeighbourhood2 = true;
                            VisitNeighbourhood3 = true;
                            if (p > 0) {
                                VisitPeriod1[p - 1] = true;
                                VisitPeriod2[p - 1] = true;
                                VisitPeriod3[p - 1] = true;
                            }
                            VisitPeriod1[p] = true;
                            VisitPeriod2[p] = true;
                            VisitPeriod3[p] = true;
                            if (p < numPeriods) {
                                VisitPeriod1[p + 1] = true;
                                VisitPeriod2[p + 1] = true;
                                VisitPeriod3[p + 1] = true;
                            }
                        } else {
                            VisitPeriod1[p] = false;
                        }
                    }
                } while (exImprovedInPass);
            }

            auto tFinOp = std::chrono::high_resolution_clock::now();
            double durOp = std::chrono::duration<double>(tFinOp - tInicioOp).count();

            // Resumen de la vecindad
            double npvDespuesDeSalir = *data.GetNPV();
            double deltaVecindad = npvDespuesDeSalir - npvAntesDeEntrar;

            int act1 = 0, act2 = 0, act3 = 0;
            for (bool b : VisitPeriod1) if (b) act1++;
            for (bool b : VisitPeriod2) if (b) act2++;
            for (bool b : VisitPeriod3) if (b) act3++;

            std::cout << "\n  >> RESULTADO " << opName << ":\n";
            std::cout << "     Movimientos ejecutados: " << movesInNeighbourhood << "\n";
            std::cout << "     Delta neto de vecindad: " << (deltaVecindad >= 0 ? "+$" : "-$") << std::abs(deltaVecindad) << "\n";
            std::cout << "     NPV resultante:         $" << std::fixed << std::setprecision(2) << npvDespuesDeSalir << "\n";
            std::cout << "     Tiempo:                 " << durOp << " s\n";
            std::cout << "     Periodos activos rest.: [Exchange=" << act1 << "/" << (numPeriods+1)
                      << ", Shift-After=" << act2 << "/" << (numPeriods+1)
                      << ", Shift-Before=" << act3 << "/" << (numPeriods+1) << "]\n";

            if (movesInNeighbourhood == 0) {
                totalPassThroughs++;
                std::cout << "     >>> [PASS-THROUGH / SIN MEJORA]: Ningun bloque pudo mejorar.\n"
                          << "         El plan quedo quieto y el algoritmo continuo al siguiente operador.\n";
            } else {
                kCiclo++;
            }
        } // Fin for operadores {3, 2, 1}

        std::cout << "\n===========================================================================\n";
        std::cout << ">>> RESUMEN CICLO " << cicloNum << ":\n";
        std::cout << "    NPV al cerrar ciclo:    $" << std::fixed << std::setprecision(2) << *data.GetNPV() << "\n";
        std::cout << "    Hubo mejora en ciclo?:  " << (solutionHasImprovedInCycle ? "SI" : "NO") << "\n";
        std::cout << "    K_ciclo acumulado:      " << kCiclo << "\n";

        if (solutionHasImprovedInCycle) {
            passesWithoutImprovement = 0;
        } else {
            passesWithoutImprovement++;
        }
        std::cout << "    Pasadas sin mejora:     " << passesWithoutImprovement << " / " << maxPasses << "\n";
        std::cout << "===========================================================================\n";

    } while (passesWithoutImprovement < maxPasses);

    auto tFinTotal = std::chrono::high_resolution_clock::now();
    double durTotal = std::chrono::duration<double>(tFinTotal - tInicioTotal).count();

    // =========================================================================
    // AUDITORIA FINAL
    // =========================================================================
    std::cout << "\n\n" << std::string(80, '#') << "\n";
    std::cout << "##                   REPORTE FINAL DE AUDITORIA                          ##\n";
    std::cout << std::string(80, '#') << "\n";
    std::cout << "NPV Inicial:             $" << std::fixed << std::setprecision(2) << npvInicial << "\n";
    std::cout << "NPV Final Alcanzado:     $" << std::fixed << std::setprecision(2) << *data.GetNPV() << "\n";
    std::cout << "Ganancia Neta Total:     +$" << std::fixed << std::setprecision(2) << (*data.GetNPV() - npvInicial) << "\n";
    std::cout << "Total Ciclos Evaluados:  " << cicloNum << "\n";
    std::cout << "K_ciclo Productivos:     " << kCiclo << "\n";
    std::cout << "Tiempo de Computo Total: " << durTotal << " s\n\n";

    std::cout << "--- DESGLOSE DE MOVIMIENTOS ---\n";
    std::cout << "Total Movimientos Ejecutados:       " << allMoves.size() << "\n";
    std::cout << "  - Movimientos con Mejora Estricta: " << totalStrictImprovements << "\n";
    std::cout << "  - Movimientos con Empate (Delta=0):" << totalTies << "\n";
    std::cout << "Total Vecindades en Pass-Through:   " << totalPassThroughs << " (no hicieron nada pero el ciclo continuo)\n";
    std::cout << std::string(80, '#') << "\n";

    return 0;
}
