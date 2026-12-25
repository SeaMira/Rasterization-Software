#ifndef MOLECULAR_VIEWER_PHONE_PAGE_H
#define MOLECULAR_VIEWER_PHONE_PAGE_H

#include <string_view>

/** The page of the phone. CMake makes the code from page.html, page.js and page.css. */
namespace viewer::page
{

std::string_view html();
std::string_view script();
std::string_view style();

}  // namespace viewer::page

#endif
