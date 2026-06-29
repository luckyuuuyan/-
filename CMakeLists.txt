cmake_minimum_required(VERSION 3.16)

project(ClothDetectionGUI VERSION 0.1 LANGUAGES CXX)

set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOMOC_COMPILER_PREDEFINES OFF)
set(CMAKE_AUTORCC ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Widgets Sql LinguistTools)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets Sql LinguistTools)

set(TS_FILES ClothDetectionGUI_zh_CN.ts)

set(PROJECT_SOURCES
        main.cpp
        mainwindow.cpp
        mainwindow.h
        database.cpp
        database.h
        myscene.cpp
        myscene.h
        onnxdetector.cpp
        onnxdetector.h
        mainwindow.ui
        ${TS_FILES}
)

if(${QT_VERSION_MAJOR} GREATER_EQUAL 6)
    qt_add_executable(ClothDetectionGUI
        MANUAL_FINALIZATION
        ${PROJECT_SOURCES}
    )
    qt_create_translation(QM_FILES ${CMAKE_SOURCE_DIR} ${TS_FILES})
else()
    if(ANDROID)
        add_library(ClothDetectionGUI SHARED
            ${PROJECT_SOURCES}
        )
    else()
        add_executable(ClothDetectionGUI
            ${PROJECT_SOURCES}
        )
    endif()
    qt5_create_translation(QM_FILES ${CMAKE_SOURCE_DIR} ${TS_FILES})
endif()

# ==========================
# ONNX Runtime C++ SDK 配置
# ==========================
# 推荐目录结构：
# D:/libs/onnxruntime/include/onnxruntime_cxx_api.h
# D:/libs/onnxruntime/lib/onnxruntime.lib
# D:/libs/onnxruntime/lib/onnxruntime.dll
# 也可以在 CMake Configure 时设置：-DONNXRUNTIME_DIR=你的路径
set(ONNXRUNTIME_DIR "D:/libs/onnxruntime" CACHE PATH "ONNX Runtime C++ SDK root directory")

set(ONNXRUNTIME_INCLUDE "${ONNXRUNTIME_DIR}/include")
set(ONNXRUNTIME_LIB "${ONNXRUNTIME_DIR}/lib/onnxruntime.lib")
set(ONNXRUNTIME_DLL "${ONNXRUNTIME_DIR}/lib/onnxruntime.dll")

if(EXISTS "${ONNXRUNTIME_INCLUDE}/onnxruntime_cxx_api.h" AND EXISTS "${ONNXRUNTIME_LIB}")
    message(STATUS "ONNX Runtime C++ SDK enabled: ${ONNXRUNTIME_DIR}")
    target_compile_definitions(ClothDetectionGUI PRIVATE USE_ONNXRUNTIME)
    target_include_directories(ClothDetectionGUI PRIVATE "${ONNXRUNTIME_INCLUDE}")
    target_link_libraries(ClothDetectionGUI PRIVATE "${ONNXRUNTIME_LIB}")

    if(EXISTS "${ONNXRUNTIME_DLL}")
        add_custom_command(TARGET ClothDetectionGUI POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNXRUNTIME_DLL}"
            $<TARGET_FILE_DIR:ClothDetectionGUI>
        )
    endif()
else()
    message(WARNING "ONNX Runtime C++ SDK not found. Project will still build, but C++ ONNX inference will be disabled until ONNXRUNTIME_DIR is configured.")
endif()

target_link_libraries(ClothDetectionGUI PRIVATE
    Qt${QT_VERSION_MAJOR}::Widgets
    Qt${QT_VERSION_MAJOR}::Sql
)

set(PYTHON_HELPERS
    train.py
    export.py
    infer.py
)

foreach(helper ${PYTHON_HELPERS})
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${helper}
                   ${CMAKE_CURRENT_BINARY_DIR}/${helper}
                   COPYONLY)
    add_custom_command(TARGET ClothDetectionGUI POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_CURRENT_SOURCE_DIR}/${helper}
        $<TARGET_FILE_DIR:ClothDetectionGUI>/${helper}
    )
endforeach()

if(${QT_VERSION} VERSION_LESS 6.1.0)
  set(BUNDLE_ID_OPTION MACOSX_BUNDLE_GUI_IDENTIFIER com.example.ClothDetectionGUI)
endif()
set_target_properties(ClothDetectionGUI PROPERTIES
    ${BUNDLE_ID_OPTION}
    MACOSX_BUNDLE_BUNDLE_VERSION ${PROJECT_VERSION}
    MACOSX_BUNDLE_SHORT_VERSION_STRING ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
    MACOSX_BUNDLE TRUE
    WIN32_EXECUTABLE TRUE
)

include(GNUInstallDirs)
install(TARGETS ClothDetectionGUI
    BUNDLE DESTINATION .
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(QT_VERSION_MAJOR EQUAL 6)
    qt_finalize_executable(ClothDetectionGUI)
endif()
