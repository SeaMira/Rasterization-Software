#include "vis/compute_shader_program.h"


namespace
{
std::string readShaderSource(const char* path)
{
    std::ifstream file(path);
    if (!file)
    {
        std::cerr << "ERROR::SHADER::FILE_NOT_SUCCESSFULLY_READ: " << path << std::endl;
        return {};
    }
    std::stringstream stream;
    stream << file.rdbuf();
    return stream.str();
}
}

// constructor generates the shader on the fly
// ------------------------------------------------------------------------
ComputeShader::ComputeShader(const char* computePath, const char* computeName)
    : ComputeShader(computePath, computeName, nullptr)
{
}

ComputeShader::ComputeShader(const char* computePath, const char* computeName, const char* preludePath)
{
    m_computeName = computeName;
    // 1. retrieve the vertex/fragment source code from filePath
    std::string computeCode = readShaderSource(computePath);
    if (preludePath != nullptr)
    {
        const size_t firstLineEnd = computeCode.find('\n');
        if (firstLineEnd != std::string::npos)
        {
            // #line keeps the line numbers of the compile log pointing at each file
            computeCode.insert(firstLineEnd + 1,
                "#line 1 1\n" + readShaderSource(preludePath) + "\n#line 2 0\n");
        }
    }
    const char* cShaderCode = computeCode.c_str();
    // 2. compile shaders
    unsigned int compute;
    // compute shader
    compute = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(compute, 1, &cShaderCode, NULL);
    glCompileShader(compute);
    checkCompileErrors(compute, std::string("COMPUTE ") + computePath);

    glObjectLabel(GL_SHADER, compute, -1, computeName);
    
    // shader Program
    ID = glCreateProgram();
    glAttachShader(ID, compute);
    glLinkProgram(ID);
    checkCompileErrors(ID, "PROGRAM");
    GLint linked = GL_FALSE;
    glGetProgramiv(ID, GL_LINK_STATUS, &linked);
    // delete the shaders as they're linked into our program now and no longer necessary
    glDeleteShader(compute);
    if (linked)
        std::cout << "Loaded Compute Shader: " << computeName << "\n";
    else
        std::cerr << "FAILED to load Compute Shader: " << computeName << " (" << computePath << ")" << std::endl;
}
void ComputeShader::use() 
{ 
    glUseProgram(ID); 
}

void ComputeShader::setBool(const std::string &name, bool value) const
{         
    glUniform1i(glGetUniformLocation(ID, name.c_str()), (int)value); 
}
void ComputeShader::setInt(const std::string &name, int value) const
{ 
    glUniform1i(glGetUniformLocation(ID, name.c_str()), value); 
}
void ComputeShader::setUint(const std::string &name, unsigned int value) const
{ 
    glUniform1ui(glGetUniformLocation(ID, name.c_str()), value); 
}
void ComputeShader::setFloat(const std::string &name, float value) const
{ 
    glUniform1f(glGetUniformLocation(ID, name.c_str()), value); 
}
void ComputeShader::setVec2(const std::string &name, const glm::vec2 &value) const
{ 
    glUniform2fv(glGetUniformLocation(ID, name.c_str()), 1, &value[0]); 
}
void ComputeShader::setVec2(const std::string &name, float x, float y) const
{ 
    glUniform2f(glGetUniformLocation(ID, name.c_str()), x, y); 
}
void ComputeShader::setVec3(const std::string &name, const glm::vec3 &value) const
{ 
    glUniform3fv(glGetUniformLocation(ID, name.c_str()), 1, &value[0]); 
}
void ComputeShader::setVec3(const std::string &name, float x, float y, float z) const
{ 
    glUniform3f(glGetUniformLocation(ID, name.c_str()), x, y, z); 
}
void ComputeShader::setVec4(const std::string &name, const glm::vec4 &value) const
{ 
    glUniform4fv(glGetUniformLocation(ID, name.c_str()), 1, &value[0]); 
}
void ComputeShader::setVec4(const std::string &name, float x, float y, float z, float w) const 
{ 
    glUniform4f(glGetUniformLocation(ID, name.c_str()), x, y, z, w); 
}
void ComputeShader::setVec2I(const std::string &name, const glm::vec2 &value) const
{ 
    glUniform2i(glGetUniformLocation(ID, name.c_str()), value[0], value[1]); 
}
void ComputeShader::setVec2I(const std::string &name, int x, int y) const
{ 
    glUniform2i(glGetUniformLocation(ID, name.c_str()), x, y); 
}
void ComputeShader::setVec3I(const std::string &name, const glm::vec3 &value) const
{ 
    glUniform3i(glGetUniformLocation(ID, name.c_str()), value[0], value[1], value[2]); 
}
void ComputeShader::setVec3I(const std::string &name, int x, int y, int z) const
{ 
    glUniform3i(glGetUniformLocation(ID, name.c_str()), x, y, z); 
}
void ComputeShader::setVec4I(const std::string &name, const glm::vec4 &value) const
{ 
    glUniform4i(glGetUniformLocation(ID, name.c_str()), value[0], value[1], value[3], value[4]); 
}
void ComputeShader::setVec4I(const std::string &name, int x, int y, int z, int w) 
{ 
    glUniform4i(glGetUniformLocation(ID, name.c_str()), x, y, z, w); 
}
void ComputeShader::setMat2(const std::string &name, const glm::mat2 &mat) const
{
    glUniformMatrix2fv(glGetUniformLocation(ID, name.c_str()), 1, GL_FALSE, &mat[0][0]);
}

void ComputeShader::setMat3(const std::string &name, const glm::mat3 &mat) const
{
    glUniformMatrix3fv(glGetUniformLocation(ID, name.c_str()), 1, GL_FALSE, &mat[0][0]);
}
void ComputeShader::setMat4(const std::string &name, const glm::mat4 &mat) const
{
    glUniformMatrix4fv(glGetUniformLocation(ID, name.c_str()), 1, GL_FALSE, &mat[0][0]);
}


void ComputeShader::checkCompileErrors(GLuint shader, std::string type)
{
    const bool isProgram = type == "PROGRAM";
    GLint success = GL_FALSE;
    if (isProgram) glGetProgramiv(shader, GL_LINK_STATUS, &success);
    else glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (success) return;

    // ask for the log length so that long logs are not truncated
    GLint length = 0;
    if (isProgram) glGetProgramiv(shader, GL_INFO_LOG_LENGTH, &length);
    else glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
    std::string infoLog(length > 1 ? length : 1, '\0');
    if (isProgram) glGetProgramInfoLog(shader, length, NULL, infoLog.data());
    else glGetShaderInfoLog(shader, length, NULL, infoLog.data());

    std::cerr << (isProgram ? "ERROR::PROGRAM_LINKING_ERROR" : "ERROR::SHADER_COMPILATION_ERROR")
              << " of type: " << type << " (" << m_computeName << ")\n" << infoLog.c_str()
              << "\n -- --------------------------------------------------- -- " << std::endl;
}
