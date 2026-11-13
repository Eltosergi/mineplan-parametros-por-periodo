#include "Optimization.hpp"
#include "ProcessingOptimizer.hpp"
#include <algorithm>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <fstream>

// thread_local: cada hilo de OpenMP obtiene su propia instancia de ProcessingOptimizer
// sin necesidad de #include <omp.h> ni omp_get_thread_num().
static thread_local ProcessingOptimizer* threadLocalOpt = nullptr;
static thread_local DataStructures* threadLocalData = nullptr;

// Instrumentación per-thread: máximo 256 hilos
static constexpr int MAX_THREADS = 256;
static double threadTimeEx[MAX_THREADS] = {};
static long long threadItersEx[MAX_THREADS] = {};
static double threadTimeSA[MAX_THREADS] = {};
static long long threadItersSA[MAX_THREADS] = {};
static double threadTimeSB[MAX_THREADS] = {};
static long long threadItersSB[MAX_THREADS] = {};
static int threadIdMap[MAX_THREADS] = {};
static int numActiveThreads = 0;
static std::mutex threadMapMutex;

// INSTRUMENTACION GLOBAL - Contadores para TestShiftBefore
static int sbTotalCalls = 0;
static int sbLimitHits = 0;
static int sbTonnageExits = 0;
static int sbTestCalls = 0;
static int sbMaxChain = 0;
static long long sbTotalComparisons = 0;

// INSTRUMENTACION GLOBAL - Contadores para Exchange
static long long exTotalPairs = 0;       // pares postBlock x expBlock evaluados
static long long exTonnageRejects = 0;   // rechazados por tonnage
static long long exPredRejectsB = 0;     // rechazados por predecessors de b
static long long exPredRejectsBP = 0;    // rechazados por predecessors de bp
static long long exFeasRejects = 0;      // rechazados por feasibility (successor/predecessor constraints)
static long long exTestCalls = 0;        // llegaron a ProcessingOptimizer.Test
static int exMaxPostBlocks = 0;
static int exMaxExpBlocks = 0;
static int exTotalPasses = 0;


Optimization::Optimization(DataStructures *data,
                           ProcessingOptimizer *processingOptimizerInstance) {
  this->Data = data;
  this->ProcessingOptimizerInstance = processingOptimizerInstance;
}

void Optimization::GetOptimizedSolution() {

  std::cout << "->Optimizing the solution....." << std::endl;

  // Reset contadores de instrumentación para cada corrida
  sbTotalCalls = 0;
  sbLimitHits = 0;
  sbTonnageExits = 0;
  sbTestCalls = 0;
  sbMaxChain = 0;
  sbTotalComparisons = 0;
  exTotalPairs = 0;
  exTonnageRejects = 0;
  exPredRejectsB = 0;
  exPredRejectsBP = 0;
  exFeasRejects = 0;
  exTestCalls = 0;
  exMaxPostBlocks = 0;
  exMaxExpBlocks = 0;
  exTotalPasses = 0;
  time_t Inicio, Termino;
  double TotalTimeExchange = 0.0;
  double TotalTimeShiftAfter = 0.0;
  double TotalTimeShiftBefore = 0.0;
  auto GlobalStart = std::chrono::high_resolution_clock::now();
  double CandidateObjectiveValue, TestObjectiveValue;
  int PassesWithoutImprovement = 0, MaximumPassesWithoutImprovement = 3;

  int numPeriods = stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));

  int tries = 0;

  bool SolutionHasImproved, SolutionHasImprovedInCurrentNeighbourhood;
  bool VisitNeighbourhood1 = true, VisitNeighbourhood2 = true,
       VisitNeighbourhood3 = true;
  std::vector<bool> VisitPeriodInNeighbourhood1(
      stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods")) + 1, true),
      VisitPeriodInNeighbourhood2(
          stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods")) + 1,
          true),
      VisitPeriodInNeighbourhood3(
          stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods")) + 1,
          true);

  std::forward_list<MineBlock *> PostponableMineBlockList,
      ExpeditableMineBlockList;
  MineBlock *CandidateBlock, *CandidateBlock2;

  // thread_local se encarga de crear un ProcessingOptimizer por hilo.
  // El número de hilos se controla externamente con OMP_NUM_THREADS.
  // Resetear instrumentación per-thread
  std::fill(std::begin(threadTimeEx), std::end(threadTimeEx), 0.0);
  std::fill(std::begin(threadItersEx), std::end(threadItersEx), 0);
  std::fill(std::begin(threadTimeSA), std::end(threadTimeSA), 0.0);
  std::fill(std::begin(threadItersSA), std::end(threadItersSA), 0);
  std::fill(std::begin(threadTimeSB), std::end(threadTimeSB), 0.0);
  std::fill(std::begin(threadItersSB), std::end(threadItersSB), 0);
  std::fill(std::begin(threadIdMap), std::end(threadIdMap), -1);
  numActiveThreads = 0;

  do {
    SolutionHasImproved = false;
    // Exchange
    if (VisitNeighbourhood1) {
      std::cout << "  ->Entering Exchange Neighbourhood....." << std::endl;
      VisitNeighbourhood1 = false;
      time(&Inicio);

      int exchangePass = 0;
      do { // Beging of the While (SolutionHasImprovedInCurrentNeighbourhood)
        exchangePass++;
        exTotalPasses++;
        SolutionHasImprovedInCurrentNeighbourhood = false;

        // In this case the range is until 'NumberOfPeriod - 1', because we are
        // optimizing the solution; we don't considered the time beyond.
        for (int PeriodIndex = 0;
             PeriodIndex <
             stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
             PeriodIndex++) {
          std::cerr << "\r[Progreso] Exchange - Periodo: " << PeriodIndex << "/"
                    << numPeriods << "   " << std::flush;
          if (VisitPeriodInNeighbourhood1[PeriodIndex]) {
            std::cout << "Exchange -> Period: " + std::to_string(PeriodIndex)
                      << std::endl;
            // time(&Inicio);
            CandidateObjectiveValue = -std::numeric_limits<double>::infinity();
            this->MakePostponableMineBlockList(PeriodIndex,
                                               PostponableMineBlockList);
            this->MakeExpeditableMineBlockList(PeriodIndex + 1,
                                               ExpeditableMineBlockList);

            std::vector<MineBlock *> postBlocks(
                PostponableMineBlockList.begin(),
                PostponableMineBlockList.end());
            std::vector<MineBlock *> expBlocks(ExpeditableMineBlockList.begin(),
                                               ExpeditableMineBlockList.end());

            // Instrumentación Exchange
            if ((int)postBlocks.size() > exMaxPostBlocks) exMaxPostBlocks = (int)postBlocks.size();
            if ((int)expBlocks.size() > exMaxExpBlocks) exMaxExpBlocks = (int)expBlocks.size();
            exTotalPairs += (long long)postBlocks.size() * (long long)expBlocks.size();
            std::cerr << "  [EX] P" << PeriodIndex << " pass" << exchangePass
                      << ": post=" << postBlocks.size() << " x exp=" << expBlocks.size()
                      << " = " << (postBlocks.size() * expBlocks.size()) << " pares" << std::endl;

            for (size_t i = 0; i < postBlocks.size(); i++) {
              MineBlock *b1 = postBlocks[i];

              std::vector<double> objResults(expBlocks.size(), -std::numeric_limits<double>::infinity());

              #pragma omp parallel for schedule(dynamic)
              for (int j = 0; j < (int)expBlocks.size(); j++) {
                  // thread_local: cada hilo crea su ProcessingOptimizer una sola vez
                  if (!threadLocalOpt || threadLocalData != this->Data) {
                      delete threadLocalOpt;
                      threadLocalOpt = new ProcessingOptimizer(this->Data);
                      threadLocalData = this->Data;
                  }
                  auto tStart = std::chrono::high_resolution_clock::now();
                  MineBlock *b2 = expBlocks[j];
                  objResults[j] = this->TestExchange(
                      (*(*this->Data).GetOreBody())[b1->XIndex][b1->YIndex][b1->ZIndex],
                      (*(*this->Data).GetOreBody())[b2->XIndex][b2->YIndex][b2->ZIndex],
                      *threadLocalOpt);
                  auto tEnd = std::chrono::high_resolution_clock::now();
                  // Registrar tiempo e iteraciones por hilo
                  {
                      // Obtener un ID estable para este hilo
                      static thread_local int mySlot = -1;
                      if (mySlot == -1) {
                          std::lock_guard<std::mutex> lock(threadMapMutex);
                          mySlot = numActiveThreads++;
                      }
                      if (mySlot < MAX_THREADS) {
                          threadTimeEx[mySlot] += std::chrono::duration<double>(tEnd - tStart).count();
                          threadItersEx[mySlot]++;
                      }
                  }
              }

              for (int j = 0; j < (int)expBlocks.size(); j++) {
                  if (objResults[j] >= CandidateObjectiveValue) {
                      CandidateObjectiveValue = objResults[j];
                      CandidateBlock = b1;
                      CandidateBlock2 = expBlocks[j];
                  }
              }
            } // End postBlocks loop

            if (CandidateObjectiveValue >= (*(*this->Data).GetNPV())) {
              if ((CandidateObjectiveValue - (*(*this->Data).GetNPV())) >
                  (*(*this->Data).GetNPV()) * 0.000001) {
                SolutionHasImproved = true;
                SolutionHasImprovedInCurrentNeighbourhood = true;
                std::cout << "Valor Antes: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
                std::cout << "Valor Despues: " +
                                 std::to_string(CandidateObjectiveValue)
                          << std::endl;
                (*(*this->Data).GetNPV()) = CandidateObjectiveValue;
              }

              this->ExecuteExchange(*CandidateBlock, *CandidateBlock2);
              VisitNeighbourhood2 = true;
              VisitNeighbourhood3 = true;
              if (PeriodIndex > 0) {
                VisitPeriodInNeighbourhood1[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood2[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood3[PeriodIndex - 1] = true;
              }
              VisitPeriodInNeighbourhood1[PeriodIndex] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex] = true;
              VisitPeriodInNeighbourhood1[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex + 1] = true;
            } else {
              VisitPeriodInNeighbourhood1[PeriodIndex] = false;
            }
          } // End if (VisitPeriod)
          time(&Termino);
          //std::cout << "    Period Time: " << difftime(Termino, Inicio) << " s" << std::endl;
        } // End For PeriodIndex
      } while (SolutionHasImprovedInCurrentNeighbourhood);
      time(&Termino);

      std::cerr << "\r                                                         "
                   "      \r"
                << std::flush;
      std::cout << "    OK - Time: " << difftime(Termino, Inicio) << " s."
                << std::endl;
      TotalTimeExchange += difftime(Termino, Inicio);
    } // End of the If (VisitNeighbourhood1)

    // Shift-After
    if (VisitNeighbourhood2) {
      std::cout << "  ->Entering Shift-After Neighbourhood....." << std::endl;
      VisitNeighbourhood2 = false;
      time(&Inicio);

      int shiftAfterPass = 0;
      do { // Begin of the While (SolutionHasImprovedInCurrentNeighbourhood)
        shiftAfterPass++;
        SolutionHasImprovedInCurrentNeighbourhood = false;
        double TestObjectiveValue;
        //double TestObjectiveValueThread;
        MineBlock *PreCandidateBlock;
        //MineBlock* PreCandidateBlockThread;

        for (int PeriodIndex =
                 stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods")) -
                 1;
             PeriodIndex >= 0; PeriodIndex--) {
          std::cerr << "\r[Progreso] Shift-After - Periodo: " << PeriodIndex
                    << "/" << numPeriods << "   " << std::flush;
          if (VisitPeriodInNeighbourhood2[PeriodIndex]) {
            std::cout << "Shift-After -> Period: " + std::to_string(PeriodIndex)
                      << std::endl;

            CandidateObjectiveValue = -std::numeric_limits<double>::infinity();
            
            std::vector<MineBlock *> blocks(
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].begin(),
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].end());
  
            std::vector<double> objResults(blocks.size(), -std::numeric_limits<double>::infinity());

            #pragma omp parallel for schedule(dynamic)
            for (int idx = 0; idx < (int)blocks.size(); idx++) {
                if (!threadLocalOpt || threadLocalData != this->Data) {
                    delete threadLocalOpt;
                    threadLocalOpt = new ProcessingOptimizer(this->Data);
                    threadLocalData = this->Data;
                }
                auto tStart = std::chrono::high_resolution_clock::now();
                objResults[idx] = this->TestShiftAfter(
                    (*(*this->Data).GetOreBody())[blocks[idx]->XIndex]
                                                 [blocks[idx]->YIndex]
                                                 [blocks[idx]->ZIndex],
                    *threadLocalOpt);
                auto tEnd = std::chrono::high_resolution_clock::now();
                {
                    static thread_local int mySlot = -1;
                    if (mySlot == -1) {
                        std::lock_guard<std::mutex> lock(threadMapMutex);
                        mySlot = numActiveThreads++;
                    }
                    if (mySlot < MAX_THREADS) {
                        threadTimeSA[mySlot] += std::chrono::duration<double>(tEnd - tStart).count();
                        threadItersSA[mySlot]++;
                    }
                }
            }

            for (int idx = 0; idx < (int)blocks.size(); idx++) {
                if (objResults[idx] >= CandidateObjectiveValue) {
                    CandidateObjectiveValue = objResults[idx];
                    CandidateBlock = blocks[idx];
                }
            }

            if (CandidateObjectiveValue >= (*((*this->Data).GetNPV()))) {
              if ((CandidateObjectiveValue - (*((*this->Data).GetNPV()))) >
                  (*((*this->Data).GetNPV())) * 0.000001) {
                SolutionHasImproved = true;
                SolutionHasImprovedInCurrentNeighbourhood = true;
                std::cout << "Valor Antes: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
                (*((*this->Data).GetNPV())) = CandidateObjectiveValue;
                std::cout << "Valor Despues: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
              }

              this->ExecuteShiftAfter(*CandidateBlock);
              VisitNeighbourhood1 = true;
              VisitNeighbourhood3 = true;
              if (PeriodIndex > 0) {
                VisitPeriodInNeighbourhood1[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood2[PeriodIndex - 1] = true;
                VisitPeriodInNeighbourhood3[PeriodIndex - 1] = true;
              }
              VisitPeriodInNeighbourhood1[PeriodIndex] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex] = true;
              VisitPeriodInNeighbourhood1[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex + 1] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex + 1] = true;

            } else {
              VisitPeriodInNeighbourhood2[PeriodIndex] = false;
            }
          } // Enf If (VisitPeriodIn Neighbourhood2[periodIndex])
          //std::cout << "Llega "  + std::to_string(PeriodIndex)<< std::endl;
        } // End For PeriodIndex

      } while (SolutionHasImprovedInCurrentNeighbourhood);
      time(&Termino);

      std::cerr << "\r                                                         "
                   "      \r"
                << std::flush;
      std::cout << "    OK - Time: " << difftime(Termino, Inicio) << " s."
                << std::endl;
      TotalTimeShiftAfter += difftime(Termino, Inicio);
      //std::cout << "    OK" << std::endl;
    } // End of the If (VisitNeighbourhood2)

    // Shift-Before
    if (VisitNeighbourhood3) {
      std::cout << "  ->Entering Shift-Before Neighbourhood....." << std::endl;
      VisitNeighbourhood3 = false;
      time(&Inicio);

      int shiftBeforePass = 0;
      do { // Begin of While (SolutionHasImprovedInCurrentNeighbourhood)
        shiftBeforePass++;
        SolutionHasImprovedInCurrentNeighbourhood = false;
        double TestObjectiveValue;
        //double TestObjectiveValueThread;
        MineBlock *PreCandidateBlock;
        //MineBlock* PreCandidateBlockThread;

        for (int PeriodIndex = 1;
             PeriodIndex <=
             stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
             PeriodIndex++) {
          std::cerr << "\r[Progreso] Shift-Before - Periodo: " << PeriodIndex
                    << "/" << numPeriods << " (Fallos: " << PassesWithoutImprovement << ")   "
                    << std::flush;
          if (VisitPeriodInNeighbourhood3[PeriodIndex]) {
            std::cout << "Shift-Before -> Period: " +
                             std::to_string(PeriodIndex)
                      << std::endl;

            CandidateObjectiveValue = -std::numeric_limits<double>::infinity();

            // Find candidate solution
            std::vector<MineBlock *> blocks(
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].begin(),
                (*(*this->Data).GetBlocksInPeriod())[PeriodIndex].end());

            std::vector<double> objResults(blocks.size(), -std::numeric_limits<double>::infinity());

            #pragma omp parallel for schedule(dynamic)
            for (int idx = 0; idx < (int)blocks.size(); idx++) {
                if (!threadLocalOpt || threadLocalData != this->Data) {
                    delete threadLocalOpt;
                    threadLocalOpt = new ProcessingOptimizer(this->Data);
                    threadLocalData = this->Data;
                }
                auto tStart = std::chrono::high_resolution_clock::now();
                objResults[idx] = this->TestShiftBefore(
                    (*(*this->Data).GetOreBody())[blocks[idx]->XIndex]
                                                 [blocks[idx]->YIndex]
                                                 [blocks[idx]->ZIndex],
                    *threadLocalOpt);
                auto tEnd = std::chrono::high_resolution_clock::now();
                {
                    static thread_local int mySlot = -1;
                    if (mySlot == -1) {
                        std::lock_guard<std::mutex> lock(threadMapMutex);
                        mySlot = numActiveThreads++;
                    }
                    if (mySlot < MAX_THREADS) {
                        threadTimeSB[mySlot] += std::chrono::duration<double>(tEnd - tStart).count();
                        threadItersSB[mySlot]++;
                    }
                }
            }

            for (int idx = 0; idx < (int)blocks.size(); idx++) {
                if (objResults[idx] >= CandidateObjectiveValue) {
                    CandidateObjectiveValue = objResults[idx];
                    CandidateBlock = blocks[idx];
                }
            }

            // If candidate solution supercedes incumbent, then candidate
            // becomes the new incumbent
            if (CandidateObjectiveValue >= (*(*this->Data).GetNPV())) {
  
              //std::cout << "CandidateObjectiveValue: " << std::to_string(CandidateObjectiveValue) << " NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
              if ((CandidateObjectiveValue - (*(*this->Data).GetNPV())) >
                  (*(*this->Data).GetNPV()) * 0.000001) {
                SolutionHasImproved = true;
                SolutionHasImprovedInCurrentNeighbourhood = true;
                std::cout << "Valor Antes: " +
                                 std::to_string((*(*this->Data).GetNPV()))
                          << std::endl;
                std::cout << "Valor Despues: " +
                                 std::to_string(CandidateObjectiveValue)
                          << std::endl;
                (*(*this->Data).GetNPV()) = CandidateObjectiveValue;
              }
              //std::cout << "Shift-Before -> Valor Antes NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;

              //std::cout << "Shif-Before de: " << (*CandidateBlock).XIndex << " - " << (*CandidateBlock).YIndex << " - " << (*CandidateBlock).ZIndex << std::endl;
              this->ExecuteShiftBefore(*CandidateBlock);
              //std::cout << "Shift-Before -> Valor Despues NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;
              VisitNeighbourhood1 = true;
              VisitNeighbourhood2 = true;
              VisitPeriodInNeighbourhood1[PeriodIndex - 1] =
                  true; // may need override "false" from previous pass
              VisitPeriodInNeighbourhood2[PeriodIndex - 1] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex - 1] = true;
              VisitPeriodInNeighbourhood1[PeriodIndex] = true;
              VisitPeriodInNeighbourhood2[PeriodIndex] = true;
              VisitPeriodInNeighbourhood3[PeriodIndex] = true;

              if (PeriodIndex <
                  stoi(
                      (*(*this->Data).GetConfiguration()).at("NumberOfPeriods"))) {
                VisitPeriodInNeighbourhood1[PeriodIndex + 1] = true;
                VisitPeriodInNeighbourhood2[PeriodIndex + 1] = true;
                VisitPeriodInNeighbourhood3[PeriodIndex + 1] = true;
              }
            } else {
              VisitPeriodInNeighbourhood3[PeriodIndex] = false;
            }
          }
        } // End For PeriodIndex
      } while (SolutionHasImprovedInCurrentNeighbourhood);

      time(&Termino);

      std::cerr << "\r                                                         "
                   "      \r"
                << std::flush;
      std::cout << "    OK - Time: " << difftime(Termino, Inicio) << " s."
                << std::endl;
      TotalTimeShiftBefore += difftime(Termino, Inicio);
      //std::cout << "    Ok" << std::endl;

    } // End of the If (VisitNeighbourhood3)

    /*std::cout << "Despues de Shift Before" << std::endl;
    std::cout << "SolutionHasImproved: " << SolutionHasImproved << std::endl;
    std::cout << "PassesWithoutImprovement: " << PassesWithoutImprovement <<
    std::endl; std::cout << "Visitar Exchange: " << VisitNeighbourhood1 <<
    std::endl; std::cout << "Visitar Shift-After: " << VisitNeighbourhood2 <<
    std::endl; std::cout << "Visitar Shift-Before: " << VisitNeighbourhood3 <<
    std::endl;*/

    if (SolutionHasImproved) {
      PassesWithoutImprovement = 0;
    } else {
      PassesWithoutImprovement++;
    }


  } while (PassesWithoutImprovement < MaximumPassesWithoutImprovement);

  //std::cout << "  Optimized NPV: " + std::to_string((*(*this->Data).GetNPV())) << std::endl;

  auto GlobalEnd = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> GlobalDiff = GlobalEnd - GlobalStart;

  auto printReport = [&](std::ostream& out) {
      out << "\n============================================\n";
      out << "Tiempo Total Optimization: " << GlobalDiff.count() << " s\n";
      out << std::fixed << std::setprecision(2)
                << "NPV Final: " << (*(*this->Data).GetNPV()) << "\n";
      out << "1. Exchange (N1):     " << TotalTimeExchange << " s\n";
      out << "2. Shift-After (N2):  " << TotalTimeShiftAfter << " s\n";
      out << "3. Shift-Before (N3): " << TotalTimeShiftBefore << " s\n";
      out << "============================================\n";
      out << "\n--- INSTRUMENTACION EXCHANGE ---\n";
      out << "Total pares evaluados (post x exp):    " << exTotalPairs << "\n";
      out << "Rechazados por tonnage:                " << exTonnageRejects << "\n";
      out << "Rechazados por predecessors de b:      " << exPredRejectsB << "\n";
      out << "Rechazados por predecessors de bp:     " << exPredRejectsBP << "\n";
      out << "Rechazados por feasibility:            " << exFeasRejects << "\n";
      out << "Llegaron a ProcessingOpt.Test:         " << exTestCalls << "\n";
      out << "Max postBlocks en un periodo:          " << exMaxPostBlocks << "\n";
      out << "Max expBlocks en un periodo:           " << exMaxExpBlocks << "\n";
      out << "Total pasadas Exchange:                " << exTotalPasses << "\n";
      double rejectRate = exTotalPairs > 0 ? 100.0 * (1.0 - (double)exTestCalls / exTotalPairs) : 0;
      out << "Tasa de rechazo rapido:                " << std::fixed << std::setprecision(2) << rejectRate << "%\n";
      out << "====================================\n";
      out << "\n--- INSTRUMENTACION SHIFT-BEFORE ---\n";
      out << "Total llamadas a TestShiftBefore:    " << sbTotalCalls << "\n";
      out << "Veces que el limite se activo:        " << sbLimitHits << "\n";
      out << "Veces cortado por tonelaje:           " << sbTonnageExits << "\n";
      out << "Veces que llego a ProcessingOpt.Test:  " << sbTestCalls << "\n";
      out << "Cadena mas larga (comparaciones):     " << sbMaxChain << "\n";
      out << "Cadena promedio: "
                << (sbTotalCalls > 0 ? (double)sbTotalComparisons / sbTotalCalls : 0) << "\n";
      out << "====================================\n";
      
      auto printLoadBalance = [&](const char* name, double* threadTimeArr, long long* threadItersArr, int numThreads) {
          out << "\n--- BALANCE DE CARGA (" << name << ") ---\n";
          int threadsUsed = 0;
          double maxTime = 0, minTime = 1e18;
          long long totalItersCombined = 0;
          for (int i = 0; i < numThreads && i < MAX_THREADS; i++) {
              if (threadItersArr[i] > 0) { // Ignorar hilos sin iteraciones
                  threadsUsed++;
                  out << "Hilo " << std::setw(3) << i
                            << ": " << std::setw(10) << threadItersArr[i] << " iteraciones, "
                            << std::fixed << std::setprecision(3) << threadTimeArr[i] << " s\n";
                  if (threadTimeArr[i] > maxTime) maxTime = threadTimeArr[i];
                  if (threadTimeArr[i] < minTime) minTime = threadTimeArr[i];
                  totalItersCombined += threadItersArr[i];
              }
          }
          out << "Hilos que participaron: " << threadsUsed << " (de " << numThreads << " activos globales)\n";
          if (threadsUsed > 0 && maxTime > 0) {
              double imbalance = 100.0 * (maxTime - minTime) / maxTime;
              out << "Desbalance maximo: " << std::fixed << std::setprecision(1) << imbalance << "%\n";
          } else {
              out << "Desbalance maximo: 0.0%\n";
          }
          out << "Total iteraciones: " << totalItersCombined << "\n";
          out << "====================================\n";
      };

      printLoadBalance("Exchange N1", threadTimeEx, threadItersEx, numActiveThreads);
      printLoadBalance("Shift-After N2", threadTimeSA, threadItersSA, numActiveThreads);
      printLoadBalance("Shift-Before N3", threadTimeSB, threadItersSB, numActiveThreads);
      out << "\n";
  };

  // Imprimir en consola
  printReport(std::cout);

  // Escribir en archivo (modo append para guardar el historial de corridas)
  std::ofstream outFile("Optimization_Instrumentation.txt", std::ios::app);
  if (outFile.is_open()) {
      printReport(outFile);
      outFile.close();
      std::cout << "-> Los resultados de la instrumentacion se guardaron en 'Optimization_Instrumentation.txt'\n";
  }
}

void Optimization::MakePostponableMineBlockList(
    int periodIndex, std::forward_list<MineBlock *> &postponableMineBlockList) {
  // Clear existing content of list
  postponableMineBlockList.clear();

  for (MineBlockSet::iterator mineBlockIterator =
           (*(*this->Data).GetBlocksInPeriod())[periodIndex].begin();
       mineBlockIterator !=
       (*(*this->Data).GetBlocksInPeriod())[periodIndex].end();
       ++mineBlockIterator) {
    if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] <
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*mineBlockIterator]) {
      postponableMineBlockList.push_front(*mineBlockIterator);
    }
  }
}

void Optimization::MakeExpeditableMineBlockList(
    int periodIndex, std::forward_list<MineBlock *> &expeditableMineBlockList) {
  expeditableMineBlockList.clear();

  for (MineBlockSet::iterator mineBlockIterator =
           (*(*this->Data).GetBlocksInPeriod())[periodIndex].begin();
       mineBlockIterator !=
       (*(*this->Data).GetBlocksInPeriod())[periodIndex].end();
       ++mineBlockIterator) {
    //if ((*mineBlockIterator)->XIndex == 1 and (*mineBlockIterator)->YIndex == 16 and (*mineBlockIterator)->ZIndex == 1){
    //  std::cout << "ERROR.................... ERROR" << std::endl;
    //}
    if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] >
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*mineBlockIterator]) {
      expeditableMineBlockList.push_front(*mineBlockIterator);
    }
  }
}

double Optimization::TestShiftBefore(MineBlock &b,
                                     ProcessingOptimizer &processingOptimizerInstance) {
  sbTotalCalls++;

  int numPeriods = stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
  MineBlockSet TransferredBlocks;
  std::forward_list<MineBlock *> ActiveBlocks, UnexploredBlocks;
  int CurrentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
  int TargetPeriod = CurrentPeriod - 1;
  double RemainingMineTonnageCapacity =
      (*(*this->Data).GetMaximumMiningTonnageOfPeriod())[TargetPeriod] -
      (*(*this->Data).GetMiningTonnageOfPeriod())[TargetPeriod];
  double TransferredMiningTonnage = 0;
  ActiveBlocks.push_front(&b);
  TransferredBlocks.insert(&b);

  int currentComparisons = 0;

  do {
    for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
             ActiveBlocks.begin();
         MineBlockIteratorList != ActiveBlocks.end(); ++MineBlockIteratorList) {
      TransferredMiningTonnage +=
          (*this->Data).GetRockTonnageOfMineBlock(*MineBlockIteratorList);
    }

    if (TransferredMiningTonnage > RemainingMineTonnageCapacity) {
      sbTonnageExits++;
      sbTotalComparisons += currentComparisons;
      if (currentComparisons > sbMaxChain)
        sbMaxChain = currentComparisons;
      return (-std::numeric_limits<double>::infinity());
    }

    do {
      currentComparisons++;
      // The following FOR counts the number of predecessors that the block has.
      // In case this number is below 9 means one or more boundaries have been
      // reached; therefore, the solution is not feasible.
      double NumberOfPredecessors = 0;

      for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
               ActiveBlocks.front()->ImmediatePredecessorBlocks.begin();
           MineBlockIteratorList !=
           ActiveBlocks.front()->ImmediatePredecessorBlocks.end();
           ++MineBlockIteratorList) {
        // Se pregunta si el bloque pertenece al UPL. Basta con que uno sólo no
        // sea parte del ULP para que se deseche la opción.
        std::unordered_set<int>::const_iterator got =
            (*(*this->Data).GetConsecutivePositions())
                .find((*MineBlockIteratorList)->ConsecutivePosition);
        if ((got == (*(*this->Data).GetConsecutivePositions()).end()) or
            (numPeriods != CurrentPeriod and
             (*(*this->Data)
                   .GetExtractionPeriodOfBlock())[*MineBlockIteratorList] == numPeriods)) {
          return (-std::numeric_limits<double>::infinity());
        }
        NumberOfPredecessors++;
      }
      // If NumberOfPredecessors == 0 means that the block is in Z = 1.
      //  Only one block is needed to invalidate the entire attempt.
      if (NumberOfPredecessors != 0 and NumberOfPredecessors < 9) {
        return (-std::numeric_limits<double>::infinity());
      }

      // This FOR takes the first mineblock of the forward_list ActiveBlocks,
      // and identifies the predecessors
      for (std::forward_list<MineBlock *>::iterator MineBlockIteratorList =
               ActiveBlocks.front()->ImmediatePredecessorBlocks.begin();
           MineBlockIteratorList !=
           ActiveBlocks.front()->ImmediatePredecessorBlocks.end();
           ++MineBlockIteratorList) {
        // This IF makes sure that the mineblocks to be considered must be from
        // the period Current (that is part of the VND)
        // Besides, It avoids that a mineblock can be considered more than once
        if (((*(*this->Data)
                   .GetExtractionPeriodOfBlock())[*MineBlockIteratorList] ==
             CurrentPeriod) and
            (TransferredBlocks.find(*MineBlockIteratorList) ==
             TransferredBlocks.end())) {

          // The predecessor blocks of the mineblock, are added to the list
          // UnexploredBlocks
          UnexploredBlocks.push_front(*MineBlockIteratorList);
          // The predecessor blocks are now considered as transferred
          TransferredBlocks.insert(*MineBlockIteratorList);
        }
      }

      // It is deleted the first mineblock of the forward_list ActiveBlocks
      ActiveBlocks.pop_front();
    } while (!ActiveBlocks.empty());

    // The mineblocks storages in UnexploredBlocks are moved to ActiveBlocks to
    // be analyzed in a future loop of the Do-While
    ActiveBlocks.swap(UnexploredBlocks);

  } while (!ActiveBlocks.empty());

  // Processing stream
  sbTestCalls++;
  sbTotalComparisons += currentComparisons;
  if (currentComparisons > sbMaxChain)
    sbMaxChain = currentComparisons;
  MineBlockSet Empty;
  return (processingOptimizerInstance.Test(CurrentPeriod, TransferredBlocks,
                                           TargetPeriod, Empty));
}

void Optimization::ExecuteShiftBefore(MineBlock &b) {
  int CurrentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
  int TargetPeriod = CurrentPeriod - 1;
  std::forward_list<MineBlock *> ActiveBlocks, UnexploredBlocks;
  MineBlockSet TransferredBlocks;

  ActiveBlocks.push_front(&b);
  TransferredBlocks.insert(&b);
  // The Initial change is carried out
  //std::cout << "Change carried out!" << std::endl;
  (*(*this->Data).GetBlocksInPeriod())[CurrentPeriod].erase(&b);
  (*(*this->Data).GetBlocksInPeriod())[TargetPeriod].insert(&b);
  (*(*this->Data).GetExtractionPeriodOfBlock())[&b] = TargetPeriod;

  do {
    do {
      for (std::forward_list<MineBlock *>::iterator MineBlockListIterator =
               ActiveBlocks.front()->ImmediatePredecessorBlocks.begin();
           MineBlockListIterator !=
           ActiveBlocks.front()->ImmediatePredecessorBlocks.end();
           ++MineBlockListIterator) {
        if ((*(*this->Data)
                  .GetExtractionPeriodOfBlock())[*MineBlockListIterator] ==
            CurrentPeriod) {
          UnexploredBlocks.push_front(*MineBlockListIterator);
          TransferredBlocks.insert(*MineBlockListIterator);
          (*(*this->Data).GetBlocksInPeriod())[CurrentPeriod].erase(
              *MineBlockListIterator);
          (*(*this->Data).GetBlocksInPeriod())[TargetPeriod].insert(
              *MineBlockListIterator);
          (*(*this->Data)
                .GetExtractionPeriodOfBlock())[*MineBlockListIterator] =
              TargetPeriod;
        }
      }
      ActiveBlocks.pop_front();

    } while (!ActiveBlocks.empty());

    ActiveBlocks.swap(UnexploredBlocks);

  } while (!ActiveBlocks.empty());

  for (MineBlockSet::iterator BlockSetIterator = TransferredBlocks.begin();
       BlockSetIterator != TransferredBlocks.end(); ++BlockSetIterator) {
    for (std::forward_list<MineBlock *>::iterator MineBlockListIterator =
             (*BlockSetIterator)->ImmediateSuccessorBlocks.begin();
         MineBlockListIterator !=
         (*BlockSetIterator)->ImmediateSuccessorBlocks.end();
         ++MineBlockListIterator) {
      if (CurrentPeriod ==
          (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
              [*MineBlockListIterator]) {
        (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
            [*MineBlockListIterator] = 0;
        for (std::forward_list<MineBlock *>::iterator MineBlockListIterator2 =
                 (*MineBlockListIterator)->ImmediatePredecessorBlocks.begin();
             MineBlockListIterator2 !=
             (*MineBlockListIterator)->ImmediatePredecessorBlocks.end();
             ++MineBlockListIterator2) {
          if ((*(*this->Data)
                    .GetExtractionPeriodOfBlock())[*MineBlockListIterator2] >
              (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
                  [*MineBlockListIterator]) {
            (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())
                [*MineBlockListIterator] =
                    (*(*this->Data).GetExtractionPeriodOfBlock())
                        [*MineBlockListIterator2];
          }
        }
      }
    }
  }

  for (MineBlockSet::iterator BlockSetIterator = TransferredBlocks.begin();
       BlockSetIterator != TransferredBlocks.end(); ++BlockSetIterator) {
    for (std::forward_list<MineBlock *>::iterator MineBlockListIterator =
             (*BlockSetIterator)->ImmediatePredecessorBlocks.begin();
         MineBlockListIterator !=
         (*BlockSetIterator)->ImmediatePredecessorBlocks.end();
         ++MineBlockListIterator) {
      if (TargetPeriod <
          (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
              [*MineBlockListIterator]) {
        (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())
            [*MineBlockListIterator] = TargetPeriod;
      }
    }
  }

  for (MineBlockSet::iterator BlockSetIterator = TransferredBlocks.begin();
       BlockSetIterator != TransferredBlocks.end(); ++BlockSetIterator) {
    (*(*this->Data).GetMiningTonnageOfPeriod())[CurrentPeriod] -=
        (*this->Data).GetRockTonnageOfMineBlock(*BlockSetIterator);
    (*(*this->Data).GetMiningTonnageOfPeriod())[TargetPeriod] +=
        (*this->Data).GetRockTonnageOfMineBlock(*BlockSetIterator);
    (*(*this->Data).GetExpectedMiningCost()) +=
        (*BlockSetIterator)->ExpectedCostOfMiningBlockInPeriod[TargetPeriod] -
        (*BlockSetIterator)->ExpectedCostOfMiningBlockInPeriod[CurrentPeriod];
    //(*(*this->Data).GetExpectedMiningPrice()) += (*BlockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[TargetPeriod] - (*BlockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[CurrentPeriod];
  }
  //std::cout << "Termina el Execute Shift-Before" << std::endl;
  //Update processing optimization data
  MineBlockSet Empty;
  (*this->ProcessingOptimizerInstance).Execute(CurrentPeriod, TransferredBlocks, TargetPeriod, Empty);
}

double Optimization::TestExchange(MineBlock& b, MineBlock& bp, ProcessingOptimizer& processingOptimizerInstance){
	int numPeriods = stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
	int initialPeriodOfB = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
	int initialPeriodOfBPrime = (*(*this->Data).GetExtractionPeriodOfBlock())[&bp];
		
	//Verify that mine tonnage constraint is satisfied. Otherwise, return (-infinity)
	if ((*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfB] + (*this->Data).GetRockTonnageOfMineBlock(&bp) - (*this->Data).GetRockTonnageOfMineBlock(&b) > (*(*this->Data).GetMaximumMiningTonnageOfPeriod())[initialPeriodOfB] or (*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfBPrime] + (*this->Data).GetRockTonnageOfMineBlock(&b) - (*this->Data).GetRockTonnageOfMineBlock(&bp) > (*(*this->Data).GetMaximumMiningTonnageOfPeriod())[initialPeriodOfBPrime]){
		#pragma omp atomic
		exTonnageRejects++;
		return (-std::numeric_limits<double>::infinity());
	}

	double NumberOfPredecessors = 0;

	for (std::forward_list<MineBlock*>::iterator MineBlockIteratorList = b.ImmediatePredecessorBlocks.begin(); MineBlockIteratorList != b.ImmediatePredecessorBlocks.end(); ++MineBlockIteratorList){
		// Se pregunta si el bloque pertenece al UPL. Basta con que uno sólo no sea parte del ULP para que sedeseche la opción.
		std::unordered_set <int>::const_iterator got = (*(*this->Data).GetConsecutivePositions()).find((*MineBlockIteratorList)->ConsecutivePosition);

		if (got == (*(*this->Data).GetConsecutivePositions()).end() or (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] == numPeriods or (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] > initialPeriodOfB){
			#pragma omp atomic
			exPredRejectsB++;
			return (-std::numeric_limits<double>::infinity());
		}
		NumberOfPredecessors++;
	}
	// If NumberOfPredecessors == 0 means that the block is at the surface (Z == MaxZ),
	// so it has no blocks above to be extracted first. In that case the loop body
	// is skipped entirely and the count stays at 0, which is a valid scenario.
	// Only one block is needed to invalidate the entire attempt.
	if (NumberOfPredecessors != 0 and NumberOfPredecessors < 9){
		//std::cout << "Se corta dentro de la cantidad de Number of Predecessors: " + std::to_string(NumberOfPredecessors) << std::endl;
		#pragma omp atomic
		exPredRejectsB++;
		return (-std::numeric_limits<double>::infinity());
	}

	NumberOfPredecessors = 0;

	for (std::forward_list<MineBlock*>::iterator MineBlockIteratorList = bp.ImmediatePredecessorBlocks.begin(); MineBlockIteratorList != bp.ImmediatePredecessorBlocks.end(); ++MineBlockIteratorList){
		// Se pregunta si el bloque pertenece al UPL. Basta con que uno sólo no sea parte del ULP para que se deseche la opción.
		std::unordered_set <int>::const_iterator got = (*(*this->Data).GetConsecutivePositions()).find((*MineBlockIteratorList)->ConsecutivePosition);

		if (got == (*(*this->Data).GetConsecutivePositions()).end() or (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] == numPeriods or (*(*this->Data).GetExtractionPeriodOfBlock())[*MineBlockIteratorList] > initialPeriodOfBPrime){
			#pragma omp atomic
			exPredRejectsBP++;
			return (-std::numeric_limits<double>::infinity());
		}
		NumberOfPredecessors++;
	}
	// Only one block is needed to invalidate the entire attempt.
	if (NumberOfPredecessors != 0 and NumberOfPredecessors < 9){
		#pragma omp atomic
		exPredRejectsBP++;
		return (-std::numeric_limits<double>::infinity());
	}
	
	//Verify that predecessor excavation contraints are satisfied. Otherwise, return (-infinity)
	if (initialPeriodOfB < initialPeriodOfBPrime){
		//Block b cannot be exchanged forward with bp if bp is a successor of b
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediateSuccessorBlocks.begin(); mineBlockIterator != b.ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
			if (*mineBlockIterator == &bp) {
				#pragma omp atomic
				exFeasRejects++;
				return (-std::numeric_limits<double>::infinity());
			}
		
		//Block b cannot be postponed beyond the its (immediate) successors
		//Note: this comparison is not necessary if b has been predetermined to be postponable (see MakePostponableMineBlockList method)
		if (initialPeriodOfBPrime > (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[&b]) {
			#pragma omp atomic
			exFeasRejects++;
			return (-std::numeric_limits<double>::infinity());
		}

		//Block bp cannot be expedited ahead of its (immediate) predecessors
		//Note: this comparison is not necessary if bp has been predetermined to be expeditable (see MakeExpeditableMineBlockList method)
		if (initialPeriodOfB < (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[&bp]) {
			#pragma omp atomic
			exFeasRejects++;
			return (-std::numeric_limits<double>::infinity());
		}
	}
	else{
		//Block b cannot be exchanged backward with bp if bp is a predecessor of b
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediatePredecessorBlocks.begin(); mineBlockIterator != b.ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (*mineBlockIterator == &bp) {
				#pragma omp atomic
				exFeasRejects++;
				return (-std::numeric_limits<double>::infinity());
			}

		//Block b cannot be expedited ahead of its (immediate) predecessors
		//Note: this comparison is not necessary if b has been predetermined to be expeditable (see MakeExpeditableMineBlockList method)
		if (initialPeriodOfBPrime < (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[&b]) {
			#pragma omp atomic
			exFeasRejects++;
			return (-std::numeric_limits<double>::infinity());
		}

		//Block bp cannot be postponed beyond the its (immediate) successors
		//Note: this comparison is not necessary if bp has been predetermined to be expeditable (see MakeExpeditableMineBlockList method)
		if (initialPeriodOfB > (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[&bp]) {
			#pragma omp atomic
			exFeasRejects++;
			return (-std::numeric_limits<double>::infinity());
		}
	}

	#pragma omp atomic
	exTestCalls++;
	MineBlockSet TransferredBlockB;
	MineBlockSet TransferredBlockBP;
	TransferredBlockB.insert(&b);
	TransferredBlockBP.insert(&bp);
	
	return (processingOptimizerInstance.Test(initialPeriodOfB, TransferredBlockB, initialPeriodOfBPrime, TransferredBlockBP));
}

void Optimization::ExecuteExchange(MineBlock& b, MineBlock& bp){
	int numPeriods = stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
	int initialPeriodOfB = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
	int initialPeriodOfBPrime = (*(*this->Data).GetExtractionPeriodOfBlock())[&bp];
	
	//Update BlocksInPeriod
	(*(*this->Data).GetBlocksInPeriod())[initialPeriodOfB].erase(&b);
	(*(*this->Data).GetBlocksInPeriod())[initialPeriodOfBPrime].insert(&b);
	(*(*this->Data).GetBlocksInPeriod())[initialPeriodOfB].insert(&bp);
	(*(*this->Data).GetBlocksInPeriod())[initialPeriodOfBPrime].erase(&bp);

	//Update ExtractionPeriodOfBlock
	(*(*this->Data).GetExtractionPeriodOfBlock())[&b] = initialPeriodOfBPrime;
	(*(*this->Data).GetExtractionPeriodOfBlock())[&bp] = initialPeriodOfB;
	
	//Update LastestImmediatePredecessorPeriodOfBlock for immediate successors of b
	if (initialPeriodOfBPrime > initialPeriodOfB) //if b has been postposed then it may become a new determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediateSuccessorBlocks.begin(); mineBlockIterator != b.ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
		{
			if (initialPeriodOfBPrime > (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator])
				(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = initialPeriodOfBPrime;
		}
	else if (initialPeriodOfBPrime < initialPeriodOfB) //if b has been expedited then there may be cases where it had been, and is no longer, a determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediateSuccessorBlocks.begin(); mineBlockIterator != b.ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfB == (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator]){ //check if it had been a determinant
				(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = 0;
				for (std::forward_list<MineBlock*>::iterator mineBlockIterator2 = (*mineBlockIterator)->ImmediatePredecessorBlocks.begin(); mineBlockIterator2 != (*mineBlockIterator)->ImmediatePredecessorBlocks.end(); ++mineBlockIterator2)
					if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2] > (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator])
						(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2];
			}

	//Update LastestImmediatePredecessorPeriodOfBlock for immediate successors of bp
	if (initialPeriodOfB > initialPeriodOfBPrime) //if bp has been postposed then it may become a new determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = bp.ImmediateSuccessorBlocks.begin(); mineBlockIterator != bp.ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
		{
			if (initialPeriodOfB > (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator])
				(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = initialPeriodOfB;
		}
	else if (initialPeriodOfB < initialPeriodOfBPrime) //if bp has been expedited then there may be cases where it had been, and is no longer, a determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = bp.ImmediateSuccessorBlocks.begin(); mineBlockIterator != bp.ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfBPrime == (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator]){ //check if it had been a determinant
				(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = 0;
				for (std::forward_list<MineBlock*>::iterator mineBlockIterator2 = (*mineBlockIterator)->ImmediatePredecessorBlocks.begin(); mineBlockIterator2 != (*mineBlockIterator)->ImmediatePredecessorBlocks.end(); ++mineBlockIterator2)
					if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2] > (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator])
						(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2];
			}

	//Update EarliestImmediateSuccessorPeriodOfBlock for immediate predecessors of b
	if (initialPeriodOfBPrime < initialPeriodOfB) // if b has been expedited then it may become a new determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediatePredecessorBlocks.begin(); mineBlockIterator != b.ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
		{
			if (initialPeriodOfBPrime < (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator])
				(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = initialPeriodOfBPrime;
		}
	else if (initialPeriodOfBPrime > initialPeriodOfB) // if b has been postponed then there may be cases where it had been, and is no longer, a determinant of EarliestImmediateSuccessorPeriodOfBlock
	{
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = b.ImmediatePredecessorBlocks.begin(); mineBlockIterator != b.ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfB == (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator]) // check if it had been a determinant
			{
				(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = numPeriods;
				for (std::forward_list<MineBlock*>::iterator mineBlockIterator2 = (*mineBlockIterator)->ImmediateSuccessorBlocks.begin(); mineBlockIterator2 != (*mineBlockIterator)->ImmediateSuccessorBlocks.end(); ++mineBlockIterator2)
					if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2] < (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator])
						(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2];
			}
	}

	//Update EarliestImmediateSuccessorPeriodOfBlock for immediate predecessors of bp
	if (initialPeriodOfB > initialPeriodOfBPrime) // if bp has been postposed then there may be cases where it had been, and is no longer, a determinant of EarliestImmediateSuccessorPeriodOfBlock
	{
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = bp.ImmediatePredecessorBlocks.begin(); mineBlockIterator != bp.ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfBPrime == (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator]) // check if it had been a determinant
			{
				(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = numPeriods;
				for (std::forward_list<MineBlock*>::iterator mineBlockIterator2 = (*mineBlockIterator)->ImmediateSuccessorBlocks.begin(); mineBlockIterator2 != (*mineBlockIterator)->ImmediateSuccessorBlocks.end(); ++mineBlockIterator2)
					if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2] < (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator])
						(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2];
			}
	}
	else if (initialPeriodOfB < initialPeriodOfBPrime) // if bp has expedited then it may become a new determinant
		for (std::forward_list<MineBlock*>::iterator mineBlockIterator = bp.ImmediatePredecessorBlocks.begin(); mineBlockIterator != bp.ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (initialPeriodOfB < (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator])
				(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = initialPeriodOfB;
				
	//Update MiningTonnageOfPeriod
	(*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfB] += (*this->Data).GetRockTonnageOfMineBlock(&bp) - (*this->Data).GetRockTonnageOfMineBlock(&b);
	(*(*this->Data).GetMiningTonnageOfPeriod())[initialPeriodOfBPrime] += (*this->Data).GetRockTonnageOfMineBlock(&b)- (*this->Data).GetRockTonnageOfMineBlock(&bp);

	//Update ExpectedMiningCost
	(*(*this->Data).GetExpectedMiningCost()) += b.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfBPrime]
				 - b.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfB]
				 + bp.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfB]
				 - bp.ExpectedCostOfMiningBlockInPeriod[initialPeriodOfBPrime];

	//Update ExpectedPriceCost
	//(*(*this->Data).GetExpectedMiningPrice())  += b.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfBPrime]
	//				 - b.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfB]
	//				 + bp.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfB]
	//				 - bp.ExpectedPriceOfMiningBlockInPeriod[initialPeriodOfBPrime];

	//Update processing optimization data
	MineBlockSet TransferredBlockB;
	MineBlockSet TransferredBlockBP;
	TransferredBlockB.insert(&b);
	TransferredBlockBP.insert(&bp);
	(*this->ProcessingOptimizerInstance).Execute(initialPeriodOfB, TransferredBlockB, initialPeriodOfBPrime, TransferredBlockBP);
}

double Optimization::TestShiftAfter(MineBlock& b, ProcessingOptimizer& processingOptimizerInstance){
	int currentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
	int targetPeriod = currentPeriod + 1;
	//std::cout << std::to_string(currentPeriod) + " - " + std::to_string(targetPeriod) << std::endl;
	std::forward_list<MineBlock*>::iterator mineBlockIterator;
	std::forward_list<MineBlock*> activeBlocks, unexploredBlocks;
	MineBlockSet transferredBlocks;

	//Verify that mine tonnage constraint is satisfied, using breadth-first-search.  Otherwise, return (-infinity)
	double remainingMineTonnageCapacity = (*(*this->Data).GetMaximumMiningTonnageOfPeriod())[targetPeriod] - (*(*this->Data).GetMiningTonnageOfPeriod())[targetPeriod];
	double transferredMiningTonnage = 0.0;
	activeBlocks.push_front(&b);
	transferredBlocks.insert(&b);
	do{
		//Tally tonnage across breadth
		for (mineBlockIterator = activeBlocks.begin(); mineBlockIterator != activeBlocks.end(); ++mineBlockIterator){
			transferredMiningTonnage += (*this->Data).GetRockTonnageOfMineBlock(*mineBlockIterator);
		}

		//Check if mine tnnage capacity is violated
		if (transferredMiningTonnage > remainingMineTonnageCapacity)
			return (-std::numeric_limits<double>::infinity());

		//Discover next layer of unexplored blocks,
		do{
			for (mineBlockIterator = activeBlocks.front()->ImmediateSuccessorBlocks.begin(); mineBlockIterator != activeBlocks.front()->ImmediateSuccessorBlocks.end(); ++mineBlockIterator){
				// Se pregunta si el bloque pertenece al UPL. Sólo se consideran bloques que pertenecen al UPL.
				std::unordered_set <int>::const_iterator got = (*(*this->Data).GetConsecutivePositions()).find((*mineBlockIterator)->ConsecutivePosition);

				if ((got != (*(*this->Data).GetConsecutivePositions()).end()) and ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] == currentPeriod) and (transferredBlocks.find(*mineBlockIterator) == transferredBlocks.end()))
				//if (((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] == currentPeriod) and
				//(transferredBlocks.find(*mineBlockIterator) == transferredBlocks.end())) //make sure that the block does not get visited twice
				{
					unexploredBlocks.push_front(*mineBlockIterator);
					transferredBlocks.insert(*mineBlockIterator);
				}
			}
			activeBlocks.pop_front();
		}
		while (!activeBlocks.empty());

		//Advance to the the next layer of blocks
		activeBlocks.swap(unexploredBlocks);
	}
	while(!activeBlocks.empty());

	MineBlockSet Empty;
	return (processingOptimizerInstance.Test(currentPeriod, transferredBlocks, targetPeriod, Empty));
}

void Optimization::ExecuteShiftAfter(MineBlock& b){
	int numPeriods = stoi((*(*this->Data).GetConfiguration()).at("NumberOfPeriods"));
	int currentPeriod = (*(*this->Data).GetExtractionPeriodOfBlock())[&b];
	int targetPeriod = currentPeriod + 1;
	std::forward_list<MineBlock*>::iterator mineBlockIterator, mineBlockIterator2;
	std::forward_list<MineBlock*> activeBlocks, unexploredBlocks;
	MineBlockSet transferredBlocks;
	MineBlockSet::iterator blockSetIterator;
	//GradeToRockAndMetalTonnageMapList transferredScenarioRockAndMetalTonnages;
	
	// Construct set of blocks to be transferred using breadth-wise traversal while updating BlocksInPeriod and ExtractionPeriodOfBlock
	activeBlocks.push_front(&b);
	transferredBlocks.insert(&b);
	(*(*this->Data).GetBlocksInPeriod())[currentPeriod].erase(&b);
	(*(*this->Data).GetBlocksInPeriod())[targetPeriod].insert(&b);
	(*(*this->Data).GetExtractionPeriodOfBlock())[&b] = targetPeriod;
	do{
		//Discover next layer of unexplored blocks 
		do{
			for (mineBlockIterator = activeBlocks.front()->ImmediateSuccessorBlocks.begin(); mineBlockIterator != activeBlocks.front()->ImmediateSuccessorBlocks.end(); ++mineBlockIterator){
				// Se pregunta si el bloque pertenece al UPL. Sólo se consideran bloques que pertenecen al UPL.
				std::unordered_set <int>::const_iterator got = (*(*this->Data).GetConsecutivePositions()).find((*mineBlockIterator)->ConsecutivePosition);

				if (got != (*(*this->Data).GetConsecutivePositions()).end() and (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] == currentPeriod){
				//if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] == currentPeriod){
					unexploredBlocks.push_front(*mineBlockIterator);
					transferredBlocks.insert(*mineBlockIterator);
					(*(*this->Data).GetBlocksInPeriod())[currentPeriod].erase(*mineBlockIterator);
					(*(*this->Data).GetBlocksInPeriod())[targetPeriod].insert(*mineBlockIterator);
					(*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator] = targetPeriod;
				}
			}
			activeBlocks.pop_front();
		}
		while (!activeBlocks.empty());

		//Advance to the the next layer of blocks
		activeBlocks.swap(unexploredBlocks);
	}
	while(!activeBlocks.empty());
	
	//Update LastestImmediatePredecessorPeriodOfBlock for immediate successors of the transfered blocks
	for (blockSetIterator = transferredBlocks.begin(); blockSetIterator != transferredBlocks.end(); ++blockSetIterator)
		//The transfered blocks are being postponed, hence may become new determinants for LastestImmediatePredecessorPeriodOfBlock
		for (mineBlockIterator = (*blockSetIterator)->ImmediateSuccessorBlocks.begin(); mineBlockIterator != (*blockSetIterator)->ImmediateSuccessorBlocks.end(); ++mineBlockIterator)
			if (targetPeriod > (*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator])
				(*(*this->Data).GetLastestImmediatePredecessorPeriodOfBlock())[*mineBlockIterator] = targetPeriod;
	
	//Update EarliestImmediateSuccessorPeriodOfBlock for immediate predecessors of the transfered blocks
	for (blockSetIterator = transferredBlocks.begin(); blockSetIterator != transferredBlocks.end(); ++blockSetIterator)
		//The transfered blocks are being postponed. There are hence cases where these blocks had been, and are no longer, determinantes of EarliestImmediateSuccessorPeriodOfBlock
		for (mineBlockIterator = (*blockSetIterator)->ImmediatePredecessorBlocks.begin(); mineBlockIterator != (*blockSetIterator)->ImmediatePredecessorBlocks.end(); ++mineBlockIterator)
			if (currentPeriod == (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator]){ //check if it had been a determinant
				(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = numPeriods;
				for (mineBlockIterator2 = (*mineBlockIterator)->ImmediateSuccessorBlocks.begin(); mineBlockIterator2 != (*mineBlockIterator)->ImmediateSuccessorBlocks.end(); ++mineBlockIterator2)
					if ((*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2] < (*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator])
						(*(*this->Data).GetEarliestImmediateSuccessorPeriodOfBlock())[*mineBlockIterator] = (*(*this->Data).GetExtractionPeriodOfBlock())[*mineBlockIterator2];
			}
	
	//Excecute transfer in mining tonnage
	for (blockSetIterator = transferredBlocks.begin(); blockSetIterator != transferredBlocks.end(); ++blockSetIterator){
		(*(*this->Data).GetMiningTonnageOfPeriod())[currentPeriod] -= (*this->Data).GetRockTonnageOfMineBlock(*blockSetIterator);
		(*(*this->Data).GetMiningTonnageOfPeriod())[targetPeriod] += (*this->Data).GetRockTonnageOfMineBlock(*blockSetIterator);
	}

	//Update ExpectedMiningCost and ExpectedMiningPrice
	for (blockSetIterator = transferredBlocks.begin(); blockSetIterator != transferredBlocks.end(); ++blockSetIterator){
		(*(*this->Data).GetExpectedMiningCost()) += (*blockSetIterator)->ExpectedCostOfMiningBlockInPeriod[targetPeriod] 
								- (*blockSetIterator)->ExpectedCostOfMiningBlockInPeriod[currentPeriod];
		//(*(*this->Data).GetExpectedMiningPrice()) += (*blockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[targetPeriod] - (*blockSetIterator)->ExpectedPriceOfMiningBlockInPeriod[currentPeriod];
	}

	MineBlockSet Empty;
	(*this->ProcessingOptimizerInstance).Execute(currentPeriod, transferredBlocks, targetPeriod, Empty);
}
